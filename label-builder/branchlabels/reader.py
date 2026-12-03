"""Read a branch dump (ROOT, written by TrackFindingAlg) into pandas tables.

The writer fills every tree one whole event at a time (under a lock), in the same event order
as event_info, so each event is a contiguous block of entries in every tree. iter_dump() relies
on that to read a few events at a time with bounded memory, and verifies it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from . import schema


@dataclass
class Dump:
    """Tables of one dump file (or of a block of its events). Columns are the ROOT branch names."""

    meta: dict
    seeds: pd.DataFrame
    seed_measurements: pd.DataFrame
    states: pd.DataFrame
    first_tracks: pd.DataFrame
    candidates: pd.DataFrame
    event_info: pd.DataFrame
    source: str = ""
    ambi_selected: pd.DataFrame | None = field(default=None)  # OUTSIDE_TF only


def _frame(tree, start=None, stop=None) -> pd.DataFrame:
    arrays = tree.arrays(library="np", entry_start=start, entry_stop=stop)
    return pd.DataFrame({name: np.asarray(arrays[name]) for name in tree.keys()})


def _read_meta(f, path) -> dict:
    if "meta" not in f:
        raise ValueError(f"{path}: no 'meta' object; not a branch dump")
    meta = json.loads(str(f["meta"]))
    version = meta.get("schema_version")
    if version != schema.SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version}, this builder reads {schema.SCHEMA_VERSION}")
    for name in schema.TREES:
        if name not in f:
            raise ValueError(f"{path}: missing tree '{name}'")
    return meta


def _read_ambi(ambi_path):
    if ambi_path is None:
        return None
    import uproot
    with uproot.open(ambi_path) as f:
        return _frame(f["ambi_selected"])


def read_dump(path: str, ambi_path: str | None = None) -> Dump:
    """Read the whole file. Fine for small dumps and tests; use iter_dump for big ones."""
    import uproot

    with uproot.open(path) as f:
        meta = _read_meta(f, path)
        tables = {name: _frame(f[name]) for name in schema.TREES}
    return Dump(meta=meta, source=str(path), ambi_selected=_read_ambi(ambi_path), **tables)


def _event_codes(tree, ev_index: pd.MultiIndex, name: str) -> np.ndarray:
    a = tree.arrays(["run", "event"], library="np")
    codes = ev_index.get_indexer(pd.MultiIndex.from_arrays([a["run"], a["event"]]))
    if (codes < 0).any():
        raise ValueError(f"tree '{name}' has events that are not in event_info")
    if (np.diff(codes) < 0).any():
        raise ValueError(f"tree '{name}' is not ordered by event like event_info; cannot read in chunks")
    return codes


def iter_dump(path: str, ambi_path: str | None = None, events_per_chunk: int = 10) -> Iterator[Dump]:
    """Yield Dumps holding up to events_per_chunk consecutive events each."""
    import uproot

    ambi = _read_ambi(ambi_path)
    with uproot.open(path) as f:
        meta = _read_meta(f, path)
        ev = _frame(f["event_info"])
        ev_index = pd.MultiIndex.from_arrays([ev["run"].to_numpy(), ev["event"].to_numpy()])
        if not ev_index.is_unique:
            raise ValueError("event_info has duplicate (run, event) rows")
        trees = [t for t in schema.TREES if t != "event_info"]
        codes = {t: _event_codes(f[t], ev_index, t) for t in trees}
        for lo in range(0, len(ev), events_per_chunk):
            hi = min(lo + events_per_chunk, len(ev))
            tables = {}
            for t in trees:
                a, b = np.searchsorted(codes[t], lo, "left"), np.searchsorted(codes[t], hi, "left")
                tables[t] = _frame(f[t], int(a), int(b))
            tables["event_info"] = ev.iloc[lo:hi].reset_index(drop=True)
            chunk_ambi = None
            if ambi is not None:
                keep = pd.MultiIndex.from_arrays([ambi["run"].to_numpy(), ambi["event"].to_numpy()]).isin(
                    ev_index[lo:hi])
                chunk_ambi = ambi[keep].reset_index(drop=True)
            yield Dump(meta=meta, source=str(path), ambi_selected=chunk_ambi, **tables)
