"""Memory-mapped token shard reader.

Shards are flat ``uint16`` arrays of token ids, one file each. ``uint16`` caps the
vocab at 65535, which is why the default config uses 32768.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenShard:
    def __init__(self, path: str | Path, seq_len: int, device: str | torch.device = "cpu") -> None:
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.device = device
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{self.path} holds {len(self.data)} tokens, too few for seq_len={seq_len}")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(
            len(self.data) - self.seq_len - 1, (batch_size,), generator=generator
        )
        x = torch.stack(
            [torch.from_numpy(self.data[i : i + self.seq_len].astype(np.int64)) for i in ix]
        )
        y = torch.stack(
            [torch.from_numpy(self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in ix]
        )
        if str(self.device) != "cpu":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    shard: TokenShard,
    batch_size: int,
    eval_iters: int = 50,
) -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = shard.get_batch(batch_size)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()
