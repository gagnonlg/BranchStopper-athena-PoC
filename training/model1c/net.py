"""The Model 1C network itself (torch only, no lightning), so that export/inference
code can import it without pulling in lightning/torchmetrics."""

from __future__ import annotations

from torch import Tensor, nn


class GRUStopper(nn.Module):
    """p_safe(t) = sigmoid(w . h_t + b), h_t = GRU(x_t, h_{t-1}), h_0 = 0."""

    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, F] -> logits [B, T] (one score per step; causal)."""
        h, _ = self.gru(x)
        return self.head(h).squeeze(-1)
