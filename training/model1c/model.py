"""Model 1C (one-layer GRU, hidden 32, logistic head) as a LightningModule."""

from __future__ import annotations

import lightning as L
import torch
import torchmetrics
from torch import Tensor, nn
from torch.nn import functional as F

from .net import GRUStopper  # noqa: F401  (re-exported: model1c.model.GRUStopper)


class Model1C(L.LightningModule):
    def __init__(self, input_size: int, hidden_size: int = 32, lr: float = 1e-3,
                 pos_weight: float | None = None):
        super().__init__()
        self.save_hyperparameters()
        self.net = GRUStopper(input_size, hidden_size)
        self.val_auroc = torchmetrics.classification.BinaryAUROC()

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def _loss(self, batch) -> tuple[Tensor, Tensor, Tensor, int]:
        logits = self(batch["x"])
        m = batch["loss_mask"]
        lo, y = logits[m], batch["y"][m]
        pw = None if self.hparams.pos_weight is None else lo.new_tensor(self.hparams.pos_weight)
        loss = F.binary_cross_entropy_with_logits(lo, y, pos_weight=pw, reduction="mean")
        return loss, lo, y, int(m.sum())

    def training_step(self, batch, batch_idx):
        loss, _, _, n = self._loss(batch)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite TRAIN loss")
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, lo, y, n = self._loss(batch)
        # epoch value = target-weighted mean over all VALIDATION targets (exact)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
        self.val_auroc.update(torch.sigmoid(lo), y.long())

    def on_validation_epoch_end(self):
        self.log("val_auroc", self.val_auroc.compute(), prog_bar=True)
        self.val_auroc.reset()

    def predict_step(self, batch, batch_idx):
        p = torch.sigmoid(self(batch["x"]))
        m = batch["owned_mask"]
        return batch["rows"][m], p[m]

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
