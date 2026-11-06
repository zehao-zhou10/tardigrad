"""Stage B training for fine-grained circuit units.

Fine units are MLP neurons, directions in an MLP output, and directions in a
head's ``o_proj`` contribution.  Stage B trains *only* the parameter slices
that realise those units, keeps the orthogonal complement of every touched
matrix bit-for-bit at its snapshot value (as far as the floating point
projection allows), and provides size/kind-matched random controls drawn from
the same direction bases.

The module is deliberately data-light: the driver builds label-free episodes
and calls :func:`train_fine_target_set`.  Nothing here reads the post-hoc
primitive label of a discovered cluster.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn

from tardigrad.circuits.fine_units import (
    DirectionBasis,
    iter_fine_units,
    matched_fine_random_sets,
    site_key,
)
from tardigrad.circuits.units import CircuitUnit, parse_unit_name
from tardigrad.edit.components import model_dims


INIT_STD_FALLBACK = 0.02


# --------------------------------------------------------------------- loading


def load_direction_bases(path: str | Path) -> dict[str, DirectionBasis]:
    """Load the discovery-time direction bases saved next to ``probe.json``."""
    payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"direction bases payload is not a dict: {type(payload).__name__}")
    bases: dict[str, DirectionBasis] = {}
    for key, row in payload.items():
        directions = row.get("directions")
        if directions is None:
            continue
        bases[str(key)] = DirectionBasis(
            key=str(row.get("key") or key),
            kind=str(row.get("kind") or ""),
            layer=int(row.get("layer") or 0),
            head=row.get("head"),
            directions=directions.detach().float().cpu(),
            explained_variance=[float(x) for x in (row.get("explained_variance") or [])],
            total_variance=float(row.get("total_variance") or 0.0),
            n_samples=int(row.get("n_samples") or 0),
        )
    return bases


def _initializer_std(model: nn.Module) -> float:
    value = getattr(getattr(model, "config", None), "initializer_range", None)
    try:
        std = float(value)
    except (TypeError, ValueError):
        return INIT_STD_FALLBACK
    return std if std > 0 else INIT_STD_FALLBACK


def _param_name(
    model: nn.Module,
    layer: int,
    suffix: str | tuple[str, ...],
    *,
    required: bool = True,
) -> str | None:
    """Resolve a layer parameter, accepting architecture-specific suffixes.

    GPT-NeoX spells the same matrices ``attention.dense`` and
    ``mlp.dense_4h_to_h``; callers pass the alternatives in preference order.
    """
    suffixes = (suffix,) if isinstance(suffix, str) else tuple(suffix)
    for candidate in suffixes:
        tail = f"layers.{int(layer)}.{candidate}"
        for name, _ in model.named_parameters():
            if name == tail or name.endswith("." + tail):
                return name
    if required:
        tails = " or ".join(f"layers.{int(layer)}.{candidate}" for candidate in suffixes)
        raise KeyError(f"cannot find parameter {tails!r} on {type(model).__name__}")
    return None


def _orthonormal_rows(rows: Tensor) -> Tensor:
    """Return orthonormal rows spanning ``rows`` (already orthonormal in practice)."""
    matrix = rows.detach().float().cpu()
    if matrix.numel() == 0:
        return matrix
    # QR on the transpose gives an orthonormal basis for the row space.
    q, _r = torch.linalg.qr(matrix.transpose(0, 1))
    return q.transpose(0, 1).contiguous()


def _mask_from_indices(size: int, indices: Iterable[int]) -> Tensor:
    mask = torch.zeros(int(size), dtype=torch.bool)
    for index in set(int(x) for x in indices):
        if index < 0 or index >= int(size):
            raise IndexError(f"target index {index} outside [0, {size})")
        mask[index] = True
    return mask


# --------------------------------------------------------------- target set


@dataclass
class MatrixTarget:
    """A touched weight matrix and the slice/projector that may change."""

    name: str
    layer: int
    kind: str  # mlp_rows | down | o_proj
    rows: Tensor | None = None  # bool mask over output rows (gate/up neurons)
    cols: Tensor | None = None  # bool mask over intermediate columns (down neurons)
    span: Tensor | None = None  # [rank, hidden] orthonormal output directions
    head_spans: dict[int, Tensor] = field(default_factory=dict)  # col start -> [rank, hidden]

    def to(self, device: torch.device, dtype: torch.dtype) -> "MatrixTarget":
        if self.rows is not None:
            self.rows = self.rows.to(device=device)
        if self.cols is not None:
            self.cols = self.cols.to(device=device)
        if self.span is not None:
            self.span = self.span.to(device=device, dtype=dtype)
        self.head_spans = {
            int(start): span.to(device=device, dtype=dtype)
            for start, span in self.head_spans.items()
        }
        return self


@dataclass
class FineTargetSet:
    """Parameter slices for a mixed set of fine units."""

    units: list[CircuitUnit]
    matrices: dict[str, MatrixTarget]
    bases: dict[str, DirectionBasis]
    param_count: int
    kind_mix: dict[str, int]
    layer_span: list[int] | None
    hidden: int
    intermediate: int
    head_dim: int

    # ------------------------------------------------------------ lifecycle
    def parameters(self, model: nn.Module) -> dict[str, nn.Parameter]:
        lookup = dict(model.named_parameters())
        return {name: lookup[name] for name in self.matrices}

    def touched_names(self) -> list[str]:
        return sorted(self.matrices)

    def snapshot(self, model: nn.Module) -> dict[str, Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in self.parameters(model).items()
        }

    def restore(self, model: nn.Module, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for name, parameter in self.parameters(model).items():
                cached = state.get(name)
                if cached is not None:
                    parameter.copy_(cached)

    def install(self, model: nn.Module) -> list[nn.Parameter]:
        """Freeze everything except the touched matrices, return trainables."""
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainable: list[nn.Parameter] = []
        for parameter in self.parameters(model).values():
            parameter.requires_grad_(True)
            trainable.append(parameter)
        return trainable

    def release(self, model: nn.Module) -> None:
        for parameter in self.parameters(model).values():
            parameter.requires_grad_(False)

    # --------------------------------------------------------------- resets
    def reset(self, model: nn.Module, seed: int = 0) -> dict[str, Any]:
        """Re-initialise only the target slices.

        Order for a matrix touched by both neurons and directions: the
        direction span is reset first, then neuron rows/columns are reset last,
        so a neuron column is wholly fresh and never half-overwritten.
        """
        std = _initializer_std(model)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        params = self.parameters(model)
        reset_names: list[str] = []
        with torch.no_grad():
            for name, spec in self.matrices.items():
                parameter = params[name]
                weight = parameter.data
                if spec.span is not None:
                    span = spec.span.to(device=weight.device, dtype=weight.dtype)
                    coordinates = span @ weight
                    fresh = _fresh(coordinates.shape, std, generator).to(
                        device=weight.device, dtype=weight.dtype
                    )
                    weight.add_(span.transpose(0, 1) @ (fresh - coordinates))
                for start, span_value in sorted(spec.head_spans.items()):
                    span = span_value.to(device=weight.device, dtype=weight.dtype)
                    end = int(start) + int(self.head_dim)
                    block = weight[:, int(start) : end]
                    coordinates = span @ block
                    fresh = _fresh(coordinates.shape, std, generator).to(
                        device=weight.device, dtype=weight.dtype
                    )
                    block.add_(span.transpose(0, 1) @ (fresh - coordinates))
                if spec.rows is not None:
                    rows = spec.rows.to(device=weight.device)
                    fresh = _fresh(
                        (int(rows.sum()), weight.shape[1]), std, generator
                    ).to(device=weight.device, dtype=weight.dtype)
                    weight[rows] = fresh
                if spec.cols is not None:
                    cols = spec.cols.to(device=weight.device)
                    fresh = _fresh(
                        (weight.shape[0], int(cols.sum())), std, generator
                    ).to(device=weight.device, dtype=weight.dtype)
                    weight[:, cols] = fresh
                reset_names.append(name)
        return {
            "seed": int(seed),
            "std": float(std),
            "parameters": sorted(reset_names),
            "param_count": int(self.param_count),
        }

    # ------------------------------------------------------------ gradients
    def project_gradients(self, model: nn.Module) -> None:
        """Mask/project gradients so only target coordinates can move."""
        for name, parameter in self.parameters(model).items():
            if parameter.grad is None:
                continue
            spec = self.matrices[name]
            grad = parameter.grad
            if spec.span is not None:
                span = spec.span.to(device=grad.device, dtype=grad.dtype)
                projected = span.transpose(0, 1) @ (span @ grad)
                if spec.cols is not None:
                    cols = spec.cols.to(device=grad.device)
                    complement = grad * cols.unsqueeze(0)
                    complement = complement - span.transpose(0, 1) @ (span @ complement)
                    projected = projected + complement
                grad.copy_(projected)
            elif spec.head_spans:
                zero = torch.zeros_like(grad)
                for start, span_value in sorted(spec.head_spans.items()):
                    span = span_value.to(device=grad.device, dtype=grad.dtype)
                    end = int(start) + int(self.head_dim)
                    block = grad[:, int(start) : end]
                    zero[:, int(start) : end] = span.transpose(0, 1) @ (span @ block)
                grad.copy_(zero)
            elif spec.rows is not None:
                rows = spec.rows.to(device=grad.device)
                grad.mul_(rows.unsqueeze(1).to(grad.dtype))
            elif spec.cols is not None:
                cols = spec.cols.to(device=grad.device)
                grad.mul_(cols.unsqueeze(0).to(grad.dtype))

    def restore_complement(self, model: nn.Module, snapshot: dict[str, Tensor]) -> None:
        """Undo any drift outside the target subspace after an optimiser step.

        Directions use ``W = P W + (I - P) W_snapshot``.  When neurons share a
        matrix, the complement is additionally restricted to the neuron mask,
        i.e. ``W = P W + (I - P) (W_snapshot * M)``.
        """
        params = self.parameters(model)
        with torch.no_grad():
            for name, spec in self.matrices.items():
                weight = params[name].data
                cached = snapshot[name].to(device=weight.device, dtype=weight.dtype)
                if spec.span is not None:
                    span = spec.span.to(device=weight.device, dtype=weight.dtype)
                    current_target = span.transpose(0, 1) @ (span @ weight)
                    if spec.cols is not None:
                        cols = spec.cols.to(device=weight.device)
                        # Neuron columns may change outside the span; every
                        # other column keeps its snapshot complement.
                        current_cols = weight * cols.unsqueeze(0)
                        current_cols = current_cols - span.transpose(0, 1) @ (
                            span @ current_cols
                        )
                        snapshot_cols = cached * (~cols).unsqueeze(0)
                        snapshot_cols = snapshot_cols - span.transpose(0, 1) @ (
                            span @ snapshot_cols
                        )
                        weight.copy_(current_target + current_cols + snapshot_cols)
                    else:
                        base_complement = cached - span.transpose(0, 1) @ (span @ cached)
                        weight.copy_(current_target + base_complement)
                elif spec.head_spans:
                    # Capture every trained head block before overwriting the
                    # untouched columns with the snapshot.
                    current_blocks = {
                        int(start): weight[
                            :, int(start) : int(start) + int(self.head_dim)
                        ].clone()
                        for start in spec.head_spans
                    }
                    weight.copy_(cached)
                    for start, span_value in sorted(spec.head_spans.items()):
                        span = span_value.to(device=weight.device, dtype=weight.dtype)
                        begin = int(start)
                        end = begin + int(self.head_dim)
                        current = current_blocks[begin]
                        target = span.transpose(0, 1) @ (span @ current)
                        complement = cached[:, begin:end] - span.transpose(0, 1) @ (
                            span @ cached[:, begin:end]
                        )
                        weight[:, begin:end] = target + complement
                elif spec.rows is not None:
                    rows = spec.rows.to(device=weight.device)
                    weight[~rows] = cached[~rows]
                elif spec.cols is not None:
                    cols = spec.cols.to(device=weight.device)
                    weight[:, ~cols] = cached[:, ~cols]

    # ------------------------------------------------------------- reporting
    def summary(self) -> dict[str, Any]:
        return {
            "unit_names": [unit.name for unit in self.units],
            "n_units": len(self.units),
            "kind_mix": dict(self.kind_mix),
            "layer_span": list(self.layer_span) if self.layer_span else None,
            "param_count": int(self.param_count),
            "parameters": self.touched_names(),
        }


def _fresh(shape: tuple[int, ...] | torch.Size, std: float, generator: torch.Generator) -> Tensor:
    return torch.empty(tuple(int(x) for x in shape), dtype=torch.float32).normal_(
        0.0, float(std), generator=generator
    )


def _require_basis(
    bases: dict[str, DirectionBasis], unit: CircuitUnit
) -> DirectionBasis:
    key = site_key(unit.kind, unit.layer, unit.head)
    basis = bases.get(key)
    if basis is None:
        raise KeyError(f"no direction basis for {unit.name} (site {key})")
    if int(unit.index) < 0 or int(unit.index) >= int(basis.directions.shape[0]):
        raise IndexError(
            f"direction {unit.index} of {unit.name} outside rank {basis.directions.shape[0]}"
        )
    return basis


def build_fine_target_set(
    model: nn.Module,
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
) -> FineTargetSet:
    """Resolve fine unit names to parameter slices and output projectors."""
    dims = model_dims(model)
    hidden = int(dims.hidden)
    intermediate = int(dims.intermediate)
    head_dim = int(dims.head_dim)
    # De-duplicate by name; preserve first-seen order for reports.
    unique: dict[str, CircuitUnit] = {}
    for unit in units:
        unique.setdefault(unit.name, unit)
    ordered = list(unique.values())

    matrices: dict[str, MatrixTarget] = {}

    def matrix(name: str, layer: int, kind: str) -> MatrixTarget:
        if name not in matrices:
            matrices[name] = MatrixTarget(name=name, layer=int(layer), kind=kind)
        return matrices[name]

    neuron_rows: dict[int, set[int]] = {}
    neuron_cols: dict[int, set[int]] = {}
    mlp_directions: dict[int, set[int]] = {}
    head_directions: dict[tuple[int, int], set[int]] = {}
    n_neuron = n_mlp_direction = n_head_direction = 0

    for unit in ordered:
        if unit.kind == "mlp_neuron":
            neuron_rows.setdefault(int(unit.layer), set()).add(int(unit.index))
            neuron_cols.setdefault(int(unit.layer), set()).add(int(unit.index))
            n_neuron += 1
        elif unit.kind == "mlp_direction":
            _require_basis(bases, unit)
            mlp_directions.setdefault(int(unit.layer), set()).add(int(unit.index))
            n_mlp_direction += 1
        elif unit.kind == "head_direction":
            _require_basis(bases, unit)
            head_directions.setdefault(
                (int(unit.layer), int(unit.head)), set()
            ).add(int(unit.index))
            n_head_direction += 1
        else:
            raise ValueError(f"not a fine unit: {unit.name}")

    for layer, rows in neuron_rows.items():
        row_mask = _mask_from_indices(intermediate, rows)
        for suffix, kind in (
            ("mlp.gate_proj.weight", "mlp_rows"),
            ("mlp.up_proj.weight", "mlp_rows"),
            ("mlp.dense_h_to_4h.weight", "mlp_rows"),
        ):
            name = _param_name(model, layer, suffix, required=False)
            if name is None:
                continue
            spec = matrix(name, layer, kind)
            spec.rows = row_mask.clone() if spec.rows is None else (spec.rows | row_mask)
        down_name = _param_name(
            model, layer, ("mlp.down_proj.weight", "mlp.dense_4h_to_h.weight")
        )
        down = matrix(down_name, layer, "down")
        col_mask = _mask_from_indices(intermediate, neuron_cols.get(layer, ()))
        down.cols = col_mask if down.cols is None else (down.cols | col_mask)

    for layer, indices in mlp_directions.items():
        basis = bases.get(site_key("mlp_direction", layer))
        if basis is None:
            raise KeyError(f"no MLP direction basis for layer {layer}")
        span = _orthonormal_rows(basis.directions[sorted(indices)])
        down_name = _param_name(
            model, layer, ("mlp.down_proj.weight", "mlp.dense_4h_to_h.weight")
        )
        down = matrix(down_name, layer, "down")
        down.span = span if down.span is None else _orthonormal_rows(torch.cat([down.span, span], 0))

    for (layer, head), indices in head_directions.items():
        basis = bases.get(site_key("head_direction", layer, head))
        if basis is None:
            raise KeyError(f"no head direction basis for L{layer}.H{head}")
        span = _orthonormal_rows(basis.directions[sorted(indices)])
        name = _param_name(
            model, layer, ("self_attn.o_proj.weight", "attention.dense.weight")
        )
        spec = matrix(name, layer, "o_proj")
        start = int(head) * head_dim
        existing = spec.head_spans.get(start)
        spec.head_spans[start] = (
            span
            if existing is None
            else _orthonormal_rows(torch.cat([existing, span], 0))
        )

    # Validate shapes and move masks/spans to the model.
    lookup = dict(model.named_parameters())
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    for name, spec in matrices.items():
        parameter = lookup[name]
        if spec.kind == "mlp_rows" and tuple(parameter.shape) != (intermediate, hidden):
            raise ValueError(f"unexpected gate/up shape for {name}: {tuple(parameter.shape)}")
        if spec.kind == "down" and tuple(parameter.shape) != (hidden, intermediate):
            raise ValueError(f"unexpected down shape for {name}: {tuple(parameter.shape)}")
        if spec.kind == "o_proj" and tuple(parameter.shape) != (hidden, hidden):
            raise ValueError(f"unexpected o_proj shape for {name}: {tuple(parameter.shape)}")
        spec.to(device, dtype)

    # Nominal target parameters.  A neuron counts its two input rows plus the
    # output column; a direction counts one output-space direction times the
    # number of columns of its matrix.  Overlap between a direction span and a
    # neuron column is not deducted, so the number is the size of the declared
    # slices (and is identical for kind-matched random sets).
    param_count = (
        n_neuron * (2 * hidden + hidden)
        + sum(len(indices) for indices in mlp_directions.values()) * intermediate
        + sum(len(indices) for indices in head_directions.values()) * head_dim
    )
    kind_mix = {
        "mlp_neuron": n_neuron,
        "mlp_direction": n_mlp_direction,
        "head_direction": n_head_direction,
    }
    layers = [int(unit.layer) for unit in ordered]
    return FineTargetSet(
        units=ordered,
        matrices=matrices,
        bases=bases,
        param_count=int(param_count),
        kind_mix=kind_mix,
        layer_span=[min(layers), max(layers)] if layers else None,
        hidden=hidden,
        intermediate=intermediate,
        head_dim=head_dim,
    )


# ------------------------------------------------------------ random controls


def draw_matched_random_units(
    model: nn.Module,
    cluster_units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
    *,
    seed: int,
    exclude: Iterable[str] = (),
    direction_rank: int | None = None,
    layer_window: int = 4,
) -> list[CircuitUnit]:
    """Size/kind/layer-matched random fine units from the same bases."""
    rank = int(direction_rank or 0)
    if rank <= 0:
        ranks = [int(basis.directions.shape[0]) for basis in bases.values()]
        rank = max(ranks) if ranks else 16
    pool = iter_fine_units(
        model,
        kinds=("mlp_neuron", "head_direction", "mlp_direction"),
        direction_rank=rank,
    )
    # Directions are only valid where the discovery basis actually has them.
    pool = [
        unit
        for unit in pool
        if not unit.kind.endswith("_direction")
        or (
            bases.get(site_key(unit.kind, unit.layer, unit.head)) is not None
            and int(unit.index) < int(
                bases[site_key(unit.kind, unit.layer, unit.head)].directions.shape[0]
            )
        )
    ]
    excluded = set(str(name) for name in exclude) | {unit.name for unit in cluster_units}
    sets = matched_fine_random_sets(
        cluster_units,
        pool,
        random.Random(int(seed)),
        n_sets=1,
        layer_window=int(layer_window),
        exclude=excluded,
    )
    return sets[0] if sets else []


# ------------------------------------------------------------------ training


def lm_batch_loss(
    model: nn.Module,
    batch: dict[str, Tensor],
) -> Tensor:
    """Next-token cross entropy on the answer tokens (prompt/pad are -100)."""
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
    ).logits
    labels = batch["labels"][:, 1:]
    return nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
    )


def _collate(
    rows: list[dict[str, Tensor]],
    *,
    device: torch.device,
) -> dict[str, Tensor]:
    if not rows:
        raise ValueError("cannot collate an empty batch")
    width = max(int(row["input_ids"].numel()) for row in rows)
    ids = torch.full((len(rows), width), 0, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        length = int(row["input_ids"].numel())
        ids[index, :length] = row["input_ids"]
        labels[index, :length] = row["labels"]
        mask[index, :length] = 1
    return {
        "input_ids": ids.to(device),
        "labels": labels.to(device),
        "attention_mask": mask.to(device),
    }


def _cycle_batches(rows: list[dict[str, Tensor]], batch_size: int, seed: int):
    rng = random.Random(int(seed) + 7_919)
    order = list(range(len(rows)))
    cursor = len(order)
    while True:
        batch: list[dict[str, Tensor]] = []
        while len(batch) < max(1, int(batch_size)):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(rows[order[cursor]])
            cursor += 1
        yield batch


def evaluate_lm_loss(
    model: nn.Module,
    rows: list[dict[str, Tensor]],
    *,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    if not rows:
        return 0.0
    was = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(rows), max(1, int(batch_size))):
            chunk = rows[start : start + max(1, int(batch_size))]
            batch = _collate(chunk, device=device)
            total += float(lm_batch_loss(model, batch).item()) * len(chunk)
            count += len(chunk)
    model.train(was)
    return total / max(1, count)


def _probe_at(history: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    """Probe entry recorded at ``step`` (or the closest earlier one)."""
    if not history:
        return None
    if int(step) <= 0:
        return history[-1]
    chosen = None
    for entry in history:
        if int(entry.get("step") or 0) <= int(step):
            chosen = entry
        else:
            break
    return chosen or history[0]


def train_fine_target_set(
    model: nn.Module,
    target_set: FineTargetSet,
    train_rows: list[dict[str, Tensor]],
    *,
    steps: int = 400,
    lr: float = 3e-4,
    batch_size: int = 8,
    seed: int = 0,
    eval_every: int = 25,
    val_rows: list[dict[str, Tensor]] | None = None,
    early_stop_patience: int | None = 8,
    weight_decay: float = 0.0,
    progress=None,
    probe_fn=None,
) -> dict[str, Any]:
    """Train only the target slices, restoring the complement after each step.

    ``probe_fn`` is an optional callable taking the live model and returning a
    JSON-serialisable dict of held-out metrics.  It runs at every ``eval_every``
    step so a run keeps the learning curve, not just the final numbers; the
    end-of-run readout saturates long before the budget is spent and cannot
    separate arms that have all memorised the training rows.
    """
    if not train_rows:
        return {"changed": False, "reason": "no train rows", "losses": [], "param_count": target_set.param_count}
    device = next(model.parameters()).device
    snapshot = target_set.snapshot(model)
    trainable = target_set.install(model)
    optimizer = torch.optim.Adam(
        trainable,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    generator = _cycle_batches(train_rows, int(batch_size), int(seed))
    losses: list[float] = []
    val_history: list[dict[str, Any]] = []
    probe_history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_step = -1
    best_state = target_set.snapshot(model)
    stale = 0
    started = time.perf_counter()
    was_training = model.training
    model.train()
    try:
        for step in range(max(0, int(steps))):
            chunk = next(generator)
            batch = _collate(chunk, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = lm_batch_loss(model, batch)
            loss.backward()
            target_set.project_gradients(model)
            optimizer.step()
            target_set.restore_complement(model, snapshot)
            optimizer.zero_grad(set_to_none=True)
            value = float(loss.detach().item())
            losses.append(value)
            if progress is not None:
                progress(
                    "fine_stage_b_step",
                    step=step + 1,
                    steps=int(steps),
                    loss=round(value, 5),
                )
            if val_rows and int(eval_every) > 0 and (step + 1) % int(eval_every) == 0:
                val = evaluate_lm_loss(
                    model, val_rows, device=device, batch_size=int(batch_size)
                )
                val_history.append({"step": step + 1, "val_loss": round(val, 6)})
                if val + 1e-6 < best_val:
                    best_val = val
                    best_step = step + 1
                    best_state = target_set.snapshot(model)
                    stale = 0
                else:
                    stale += 1
                if progress is not None:
                    progress(
                        "fine_stage_b_val",
                        step=step + 1,
                        val_loss=round(val, 6),
                        best=best_step,
                    )
                if (
                    early_stop_patience is not None
                    and int(early_stop_patience) > 0
                    and stale >= int(early_stop_patience)
                ):
                    break
            if (
                probe_fn is not None
                and callable(probe_fn)
                and int(eval_every) > 0
                and (step + 1) % int(eval_every) == 0
            ):
                try:
                    probe = dict(probe_fn(model) or {})
                except Exception as exc:  # a probe failure must not lose the run
                    probe = {"error": f"{type(exc).__name__}: {exc}"}
                entry = {"step": step + 1, "probe": probe}
                probe_history.append(entry)
                if progress is not None:
                    progress(
                        "fine_stage_b_probe",
                        step=step + 1,
                        **{
                            key: value
                            for key, value in probe.items()
                            if isinstance(value, (int, float, str, bool))
                        },
                    )
        if val_rows and best_step > 0:
            target_set.restore(model, best_state)
    finally:
        optimizer.zero_grad(set_to_none=True)
        target_set.release(model)
        model.train(was_training)
    return {
        "changed": True,
        "param_count": int(target_set.param_count),
        "trainable_tensors": len(trainable),
        "steps": len(losses),
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "best_val_loss": best_val if best_step > 0 else None,
        "best_step": best_step,
        "val_history": val_history,
        "probe_history": probe_history,
        "probe_at_best_step": _probe_at(probe_history, best_step),
        "seconds": round(time.perf_counter() - started, 3),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
    }


# ---------------------------------------------------------- label-free data


STAGE_B_TRAIN_POOL = "stage_b_train"
STAGE_B_VAL_POOL = "stage_b_val"


def _with_pool(item, *, split: str, pool: str):
    return replace(item, split=split, meta={**(item.meta or {}), "pool": pool})


def build_held_out_examples(
    *,
    seed: int = 0,
    n_discovery_per_surface: int = 4,
    n_confirmation_per_surface: int = 2,
    n_held_out_per_surface: int = 5,
) -> list:
    """Reproduce the probe's held_out_eval primitive episodes.

    The label-free data builder consumes one RNG in a deterministic order
    (primitive -> surface -> discovery/confirmation/held-out).  Replaying the
    same counts gives the same held-out prompts without loading GSM8K/ARC.
    """
    from tardigrad.primitives.catalog import PRIMITIVE_IDS
    from tardigrad.primitives.suites import SURFACE_FORMS, _GENERATORS

    rng = random.Random(int(seed))
    rows = []
    for primitive_id in PRIMITIVE_IDS:
        generator = _GENERATORS[primitive_id]
        for surface in SURFACE_FORMS:
            for _ in range(max(0, int(n_discovery_per_surface))):
                generator(rng, "discovery", surface)
            for _ in range(max(0, int(n_confirmation_per_surface))):
                generator(rng, "confirmation", surface)
            for _ in range(max(0, int(n_held_out_per_surface))):
                rows.append(generator(rng, "held_out_eval", surface))
    return rows


def held_out_prompt_set(**kwargs) -> set[str]:
    return {str(item.prompt) for item in build_held_out_examples(**kwargs)}


def build_stage_b_examples(
    *,
    seed: int,
    n_train_per_surface: int = 14,
    n_val_per_surface: int = 2,
    forbidden_prompts: Iterable[str] = (),
    n_off_target_train: int = 0,
    n_off_target_val: int = 0,
    reasoning_n_train: int = 0,
    reasoning_n_val: int = 0,
    reasoning_skills: tuple[str, ...] = ("procedural", "gsm8k", "arc"),
) -> list:
    """Label-free Stage B pool (primitive episodes, optionally reasoning sets).

    Primitive steps use the exact generators behind the label-free search.  The
    post-hoc cluster label is never used: every step type is trained equally.
    """
    from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS
    from tardigrad.primitives.suites import SURFACE_FORMS, _GENERATORS

    forbidden = set(str(text) for text in forbidden_prompts)
    rng = random.Random(int(seed))
    rows = []
    for primitive_id in PRIMITIVE_IDS:
        generator = _GENERATORS[primitive_id]
        for surface in SURFACE_FORMS:
            for split, count, pool in (
                ("train", int(n_train_per_surface), STAGE_B_TRAIN_POOL),
                ("val", int(n_val_per_surface), STAGE_B_VAL_POOL),
            ):
                for _ in range(max(0, count)):
                    item = generator(rng, split, surface)
                    if str(item.prompt) in forbidden:
                        continue
                    rows.append(_with_pool(item, split=split, pool=pool))
    if n_off_target_train or n_off_target_val:
        from tardigrad.primitives.steps import off_target_episode

        for split, count, pool in (
            ("train", int(n_off_target_train), STAGE_B_TRAIN_POOL),
            ("val", int(n_off_target_val), STAGE_B_VAL_POOL),
        ):
            for _ in range(max(0, count)):
                item = off_target_episode(rng, split)
                item = replace(item, skill=OFF_TARGET_SKILL)
                if str(item.prompt) in forbidden:
                    continue
                rows.append(_with_pool(item, split=split, pool=pool))
    if reasoning_n_train or reasoning_n_val:
        try:
            from tardigrad.edit.data import load_skills

            loaded = load_skills(
                list(reasoning_skills),
                n_train=int(reasoning_n_train),
                n_val=int(reasoning_n_val),
                seed=int(seed),
            )
            for skill, items in loaded.items():
                for item in items:
                    if str(item.prompt) in forbidden:
                        continue
                    split = "train" if item.split == "train" else "val"
                    pool = STAGE_B_TRAIN_POOL if split == "train" else STAGE_B_VAL_POOL
                    rows.append(
                        replace(
                            item,
                            skill=f"reasoning_{skill}",
                            split=split,
                            meta={
                                **(item.meta or {}),
                                "pool": pool,
                                "reasoning_skill": skill,
                            },
                        )
                    )
        except Exception:
            # Reasoner datasets are optional; procedural episodes always work.
            pass
    return rows


def tokenize_stage_b_rows(
    tokenizer,
    examples: list,
    *,
    max_length: int,
) -> list[dict[str, Tensor]]:
    """Tokenise episodes to prompt-masked next-token LM rows."""
    from experiments.distill.edit_factor import sft_batch

    rows: list[dict[str, Tensor]] = []
    for example in examples:
        row = sft_batch(tokenizer, example, int(max_length))
        if int(row["input_ids"].numel()) < 2:
            continue
        rows.append(row)
    return rows


def filter_pool(examples: list, pool: str) -> list:
    return [
        item
        for item in examples
        if str((item.meta or {}).get("pool") or item.split) == str(pool)
    ]


# ------------------------------------------------------- paired bootstrap


def paired_bootstrap(
    a_values: list[float],
    b_values: list[float],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    from tardigrad.circuits.metrics import bootstrap_ci

    if not a_values or len(a_values) != len(b_values):
        return {
            "mean": 0.0,
            "std": 0.0,
            "lo": 0.0,
            "hi": 0.0,
            "n": 0,
            "skipped": True,
            "reason": "empty_or_mismatched",
        }
    diffs = [float(x) - float(y) for x, y in zip(a_values, b_values, strict=True)]
    result = bootstrap_ci(diffs, seed=int(seed))
    result["a_mean"] = float(sum(a_values) / len(a_values))
    result["b_mean"] = float(sum(b_values) / len(b_values))
    result["paired_positive"] = bool(float(result["lo"]) > 0.0)
    return result


def unit_param_count(model: nn.Module, units: list[CircuitUnit]) -> int:
    """Nominal parameter count without needing a target set (report helper)."""
    dims = model_dims(model)
    count = 0
    for unit in {unit.name: unit for unit in units}.values():
        if unit.kind == "mlp_neuron":
            count += 3 * int(dims.hidden)
        elif unit.kind == "mlp_direction":
            count += int(dims.intermediate)
        elif unit.kind == "head_direction":
            count += int(dims.head_dim)
        else:
            raise ValueError(f"not a fine unit: {unit.name}")
    return int(count)


def units_from_names(names: Iterable[str]) -> list[CircuitUnit]:
    found: list[CircuitUnit] = []
    for name in names:
        unit = parse_unit_name(str(name))
        if unit is None or not unit.is_fine:
            raise ValueError(f"not a fine unit name: {name!r}")
        found.append(unit)
    return found


def parity_check(
    model: nn.Module,
    cluster: FineTargetSet,
    random_target: FineTargetSet,
) -> dict[str, Any]:
    """Assert the control arm really is size/kind matched."""
    if int(cluster.param_count) != int(random_target.param_count):
        raise AssertionError(
            f"param count mismatch: circuit={cluster.param_count} random={random_target.param_count}"
        )
    if dict(cluster.kind_mix) != dict(random_target.kind_mix):
        raise AssertionError(
            f"kind mix mismatch: circuit={cluster.kind_mix} random={random_target.kind_mix}"
        )
    return {
        "cluster_param_count": int(cluster.param_count),
        "random_param_count": int(random_target.param_count),
        "equal": True,
        "kind_mix": dict(cluster.kind_mix),
    }
