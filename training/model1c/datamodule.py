"""LightningDataModule: 2 TRAIN files, 1 VALIDATION file, 1 TEST file."""

from __future__ import annotations

import logging

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .data import (PathBatcher, Preprocessor, Split, check_splits, check_train_files_disjoint,
                   load_split, target_mask_for)

log = logging.getLogger(__name__)


class _Leaves(Dataset):
    def __init__(self, batcher: PathBatcher):
        self.batcher = batcher

    def __len__(self):
        return len(self.batcher)

    def __getitem__(self, i):
        return int(self.batcher.leaves[i])

    def collate(self, leaves):
        b = self.batcher.batch(np.asarray(leaves, dtype=np.int64))
        return {k: torch.from_numpy(v) for k, v in b.items()}


class EpochShuffleSampler(Sampler[int]):
    """Permutation seeded by (seed, epoch); Lightning calls set_epoch() before every epoch.

    The order of epoch k does not depend on how many epochs ran in this process, so a run
    resumed from a checkpoint sees exactly the batches an uninterrupted run would.
    """

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist())


class BranchDataModule(L.LightningDataModule):
    def __init__(self, train: list[str], val: str, test: str, features: list[str],
                 label: str = "y_desc", batch_size: int = 512, train_target_fraction: float = 1.0,
                 seed: int = 123, allow_overlap: bool = False):
        super().__init__()
        self.train_files, self.val_file, self.test_file = list(train), val, test
        self.features, self.label = list(features), label
        self.batch_size = batch_size
        self.train_target_fraction = train_target_fraction
        self.seed = seed
        self.allow_overlap = allow_overlap
        self.splits: dict[str, Split] = {}
        self.batchers: dict[str, PathBatcher] = {}
        self.pred_batchers: dict[str, PathBatcher] = {}
        self.preprocessor: Preprocessor | None = None

    def setup(self, stage: str | None = None):
        if self.splits:
            return
        if not self.allow_overlap:
            check_train_files_disjoint(self.train_files)
        files = {"train": self.train_files, "val": [self.val_file], "test": [self.test_file]}
        for name, paths in files.items():
            log.info("loading %s: %s", name, paths)
            self.splits[name] = load_split(name, paths, self.features, self.label)
        check_splits(list(self.splits.values()), allow_overlap=self.allow_overlap)

        tr = self.splits["train"]
        # fit on the rows that are GRU inputs during training (targets + their ancestors
        # = eligible rows, since stopped states are always leaves)
        self.preprocessor = Preprocessor.fit(tr.x, tr.eligible, self.features)
        for s in self.splits.values():
            self.preprocessor.transform_(s.x)

        masks = {"train": target_mask_for(tr, self.train_target_fraction, self.seed),
                 "val": self.splits["val"].target, "test": self.splits["test"].target}
        for name, s in self.splits.items():
            self.batchers[name] = PathBatcher(s, masks[name], only_with_targets=True)
            # prediction covers every row (needed for the stopping simulation)
            self.pred_batchers[name] = PathBatcher(s, masks[name], only_with_targets=False)
            y = s.label[masks[name]]
            log.info("%s: %d rows, %d events, %d targets (%.1f%% positive), %d paths",
                     name, len(s), len(s.events()), len(y), 100 * y.mean() if len(y) else 0,
                     len(self.batchers[name]))

    def summary(self) -> dict:
        out = {}
        for name, s in self.splits.items():
            m = self.batchers[name].target_mask
            out[name] = {"files": s.files, "rows": len(s), "events": len(s.events()),
                         "targets": int(m.sum()), "positives": int(s.label[m].sum()),
                         "paths_with_targets": len(self.batchers[name])}
        return out

    def _loader(self, batcher: PathBatcher, shuffle: bool):
        ds = _Leaves(batcher)
        sampler = EpochShuffleSampler(len(ds), self.seed) if shuffle else None
        return DataLoader(ds, batch_size=self.batch_size, sampler=sampler,
                          collate_fn=ds.collate, num_workers=0)

    def train_dataloader(self):
        return self._loader(self.batchers["train"], shuffle=True)

    def val_dataloader(self):
        return self._loader(self.batchers["val"], shuffle=False)

    def predict_loader(self, name: str):
        return self._loader(self.pred_batchers[name], shuffle=False)
