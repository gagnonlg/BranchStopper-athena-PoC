"""Top-level: dump -> (features, labels, keys) -> HDF5, processed a few events at a time.

Labels never cross events (a branch tree lives inside one seed), so every event block is
built and checked on its own and appended to the output.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features as features_mod
from . import labels as labels_mod
from . import schema
from .checks import run_checks
from .features import CATEGORICAL, build_features
from .labels import FatalDumpError, Structure, build_structure, derive_labels
from .reader import Dump, iter_dump

BUILDER_VERSION = 1

KEY_COLUMNS = ["run", "event", "seed_type", "seed_index", "state_index", "measurement_index"]


class CheckError(RuntimeError):
    def __init__(self, problems: list[str]):
        super().__init__("dump consistency checks failed:\n  - " + "\n  - ".join(problems))
        self.problems = problems


@dataclass
class Result:
    structure: Structure
    labels: pd.DataFrame
    features: pd.DataFrame
    keys: pd.DataFrame
    problems: list[str]


def build(dump: Dump, strict: bool = True) -> Result:
    s = build_structure(dump)
    problems = run_checks(dump, s)
    if problems and strict:
        raise CheckError(problems)
    labels = derive_labels(dump, s)
    features = build_features(dump, s)
    keys = dump.states[KEY_COLUMNS].copy()
    return Result(structure=s, labels=labels, features=features, keys=keys, problems=problems)


class Summary:
    """Accumulates counts over event blocks."""

    TERMS = [("drop", schema.TERM_DROP), ("keep", schema.TERM_KEEP),
             ("natural", schema.TERM_NATURAL), ("lost", schema.TERM_LOST)]

    def __init__(self):
        self.c: dict[str, int] = {}
        self.fmin = self.fmax = None
        self.fnames: list[str] = []
        self.meta: dict = {}
        self.source = ""
        self.problems: list[str] = []

    def _add(self, k, v):
        self.c[k] = self.c.get(k, 0) + int(v)

    def add(self, dump: Dump, r: Result) -> None:
        self.meta, self.source = dump.meta, dump.source
        lab = r.labels
        el = lab["eligible"].to_numpy() == 1
        self._add("events", len(dump.event_info))
        self._add("seeds", len(dump.seeds))
        self._add("state_rows", len(lab))
        self._add("eligible_rows", el.sum())
        self._add("eligible_y_desc_1", (lab["y_desc"].to_numpy()[el] == 1).sum())
        for name, v in self.TERMS:
            self._add(f"term_{name}", (lab["term"].to_numpy() == v).sum())
        self._add("selected_branches", r.structure.tip_sel.sum())
        self._add("forking_states", (r.structure.n_children > 1).sum())
        self.c["max_children"] = max(self.c.get("max_children", 0),
                                     int(r.structure.n_children.max()) if len(lab) else 0)
        for v in ("dk", "d"):
            y = lab[f"y_corbin_{v}"].to_numpy()[el]
            self._add(f"corbin_{v}_pos", (y == 1).sum())
            self._add(f"corbin_{v}_neg", (y == 0).sum())
        if len(lab):
            X = r.features.to_numpy(np.float64)
            mn, mx = X.min(axis=0), X.max(axis=0)
            self.fnames = list(r.features.columns)
            self.fmin = mn if self.fmin is None else np.minimum(self.fmin, mn)
            self.fmax = mx if self.fmax is None else np.maximum(self.fmax, mx)
        self.problems += r.problems

    def to_dict(self) -> dict:
        c = self.c
        el = c.get("eligible_rows", 0)
        out = {
            "source": self.source,
            "events": c.get("events", 0),
            "seeds": c.get("seeds", 0),
            "state_rows": c.get("state_rows", 0),
            "eligible_rows": el,
            "y_desc_pos_frac": c.get("eligible_y_desc_1", 0) / el if el else float("nan"),
            "terminal_branches": {name: c.get(f"term_{name}", 0) for name, _ in self.TERMS},
            "selected_branches": c.get("selected_branches", 0),
            "max_children": c.get("max_children", 0),
            "forking_states": c.get("forking_states", 0),
            "num_measurements_cut_off": self.meta.get("num_measurements_cut_off"),
        }
        for v in ("dk", "d"):
            n1, n0 = c.get(f"corbin_{v}_pos", 0), c.get(f"corbin_{v}_neg", 0)
            out[f"y_corbin_{v}"] = {"pos": n1, "neg": n0, "excluded": el - n1 - n0,
                                    "pos_frac": n1 / (n1 + n0) if n1 + n0 else float("nan")}
        out["constant_features"] = ([n for n, a, b in zip(self.fnames, self.fmin, self.fmax) if a == b]
                                    if self.fmin is not None else [])
        if self.problems:
            out["problems"] = self.problems
        return out


class H5Writer:
    """Appends Results to one HDF5 file. Layout:

    features [N, F] float32, feature_names [F], categorical_features
    parent_row [N] int64 (global row of the parent state, -1 = root)
    keys/<col> [N], labels/<col> [N]
    attrs: builder_version, source, meta (JSON), label_doc, feature_doc, summary (JSON, at close)
    """

    COMP = dict(compression="gzip", compression_opts=4, shuffle=True)

    def __init__(self, path: str):
        import h5py
        self.h = h5py.File(path, "w")
        self.n = 0

    def _append(self, name: str, data: np.ndarray) -> None:
        if name not in self.h:
            shape = (0,) + data.shape[1:]
            chunks = (65536,) + data.shape[1:]
            self.h.create_dataset(name, shape=shape, maxshape=(None,) + data.shape[1:], dtype=data.dtype,
                                  chunks=chunks, **self.COMP)
        ds = self.h[name]
        ds.resize(self.n + len(data), axis=0)
        ds[self.n:] = data

    def append(self, dump: Dump, r: Result) -> None:
        feats = r.features
        X = feats.to_numpy(dtype=np.float32)
        if not np.isfinite(X).all():
            bad = [c for c in feats.columns if not np.isfinite(feats[c].to_numpy(np.float32)).all()]
            raise FatalDumpError(f"non-finite features: {bad}")
        if "feature_names" not in self.h:
            self.h.attrs["builder_version"] = BUILDER_VERSION
            self.h.attrs["source"] = dump.source
            self.h.attrs["meta"] = json.dumps(dump.meta)
            self.h.attrs["label_doc"] = labels_mod.__doc__ or ""
            self.h.attrs["feature_doc"] = features_mod.__doc__ or ""
            self.h.create_dataset("feature_names", data=np.array(feats.columns, dtype="S"))
            self.h.create_dataset("categorical_features",
                                  data=np.array([c for c in CATEGORICAL if c in feats.columns], dtype="S"))
            self.names = list(feats.columns)
        elif list(feats.columns) != self.names:
            raise FatalDumpError("feature columns changed between event blocks")
        if len(X) == 0:
            return
        parent = r.structure.parent_row
        self._append("features", X)
        self._append("parent_row", np.where(parent >= 0, parent + self.n, -1).astype(np.int64))
        for c in r.keys.columns:
            self._append(f"keys/{c}", r.keys[c].to_numpy())
        for c in r.labels.columns:
            self._append(f"labels/{c}", r.labels[c].to_numpy())
        self.n += len(X)

    def close(self, summary: dict | None = None) -> None:
        if summary is not None:
            self.h.attrs["summary"] = json.dumps(summary)
        self.h.close()


def build_file(dump_path: str, output: str | None, ambi_path: str | None = None, strict: bool = True,
               events_per_chunk: int = 10, log=None) -> dict:
    """Build a whole dump file. Writes output atomically (temp file, renamed at the end)."""
    summ = Summary()
    tmp = f"{output}.tmp" if output else None
    writer = H5Writer(tmp) if output else None
    try:
        for i, chunk in enumerate(iter_dump(dump_path, ambi_path, events_per_chunk)):
            r = build(chunk, strict=strict)
            summ.add(chunk, r)
            if writer:
                writer.append(chunk, r)
            if log:
                log(f"block {i}: {summ.c['events']} events, {summ.c['state_rows']} rows")
        result = summ.to_dict()
        if writer:
            writer.close(result)
            writer = None
            os.replace(tmp, output)
        return result
    finally:
        if writer:
            writer.close()
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
