"""Branch-tree reconstruction and label derivation.

Definitions (see PROJECT_KNOWLEDGE.md, "Label definitions and how they relate"):

* A terminal branch b ends at a state row: Drop (stop_result == Drop), Keep / Natural (a
  first_tracks tip), or Lost (a leaf in a CKF-error seed; CKF threw it away).
* sel(b) = 1 if any candidate derived from b's tip is in the final track collection.
* D(s) = terminal branches in the subtree rooted at s (s included).

Per state row:
  eligible        = stop_result == Continue
  y_desc          = 1 if no b in D(s) has sel(b) = 1 (safe to stop), else 0
  existing_stop   = stop_result != Continue
  final_selected  = OR over D(s) of sel(b)                           (= 1 - y_desc)
  eventually_stop_dk = AND over D(s) of [end(b) in {Drop, Keep}]
  eventually_stop_d  = AND over D(s) of [end(b) == Drop]
  y_corbin_<v>    = 1 if (existing_stop, eventually_stop_<v>, final_selected) == (0, 1, 0)
                    0 if                                               == (0, 0, 1)
                   -1 otherwise (excluded / not eligible)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import schema
from .reader import Dump


def _mi(df: pd.DataFrame, cols: list[str], last: str | None = None, last_values=None) -> pd.MultiIndex:
    arrays = [df[c].to_numpy() for c in cols]
    if last is not None:
        arrays.append(df[last].to_numpy() if last_values is None else last_values)
    return pd.MultiIndex.from_arrays(arrays)


class FatalDumpError(RuntimeError):
    """The dump is structurally unusable (labels cannot be derived)."""


@dataclass
class Structure:
    """Per-row arrays describing the branch forest. Row i = dump.states row i."""

    parent_row: np.ndarray        # int64, -1 for roots and for rows whose parent is missing
    missing_parent: np.ndarray    # bool
    depth: np.ndarray             # int32, -1 if unresolved (cycle / missing ancestor)
    n_children: np.ndarray        # int32
    seed_row: np.ndarray          # int64 row in dump.seeds, -1 if missing
    term: np.ndarray              # int8, schema.TERM_*
    tip_row: np.ndarray           # int64 row in dump.states for each first_tracks row, -1 if missing
    cand_tip: np.ndarray          # int64 row in dump.first_tracks for each candidate, -1 if missing
    cand_final: np.ndarray        # int8 resolved final selection per candidate (0/1)
    tip_sel: np.ndarray           # int8 sel(b) per first_tracks row
    self_sel: np.ndarray          # int8 sel of the branch ending at each state row (0 if not terminal)


def resolve_final_selection(dump: Dump) -> np.ndarray:
    """Final-selection flag per candidate, joining the ambiguity dump for OUTSIDE_TF."""
    ca = dump.candidates
    final = ca["final_selected"].to_numpy().astype(np.int8)
    unknown = final < 0
    if not unknown.any():
        return final
    if dump.ambi_selected is None:
        raise FatalDumpError(
            f"{unknown.sum()} candidates have final_selected = -1 (OUTSIDE_TF); "
            "pass the ambiguity dump (--ambi) to resolve them")
    amb = dump.ambi_selected
    kept = pd.MultiIndex.from_arrays([amb["run"].to_numpy(), amb["event"].to_numpy(),
                                      amb["input_track_index"].to_numpy()])
    cand_mi = pd.MultiIndex.from_arrays([ca["run"].to_numpy(), ca["event"].to_numpy(),
                                         ca["output_index"].to_numpy()])
    accepted = ca["status"].to_numpy() == schema.CAND_ACCEPTED
    in_ambi = cand_mi.isin(kept)
    out = final.copy()
    out[unknown] = (accepted & in_ambi)[unknown].astype(np.int8)
    return out


def build_structure(dump: Dump) -> Structure:
    st, ft, ca, se = dump.states, dump.first_tracks, dump.candidates, dump.seeds
    K = schema.SEED_KEY
    n = len(st)

    state_mi = _mi(st, K, "state_index")
    if not state_mi.is_unique:
        dup = int(state_mi.duplicated().sum())
        raise FatalDumpError(f"{dup} duplicate (seed, state_index) keys in states")

    parent_index = st["parent_index"].to_numpy()
    is_root = parent_index < 0
    parent_row = state_mi.get_indexer(_mi(st, K, "parent_index")).astype(np.int64)
    parent_row[is_root] = -1
    missing_parent = (~is_root) & (parent_row < 0)

    # depth by pointer propagation; rows never reached are in a cycle or under a missing parent
    depth = np.full(n, -1, dtype=np.int32)
    depth[is_root] = 0
    has_parent = parent_row >= 0
    for _ in range(n + 1):
        todo = (depth < 0) & has_parent
        if not todo.any():
            break
        pd_ = depth[parent_row[todo]]
        ready = pd_ >= 0
        if not ready.any():
            break
        idx = np.flatnonzero(todo)[ready]
        depth[idx] = pd_[ready] + 1

    n_children = np.bincount(parent_row[has_parent], minlength=n).astype(np.int32)

    seed_mi = _mi(se, K)
    if not seed_mi.is_unique:
        raise FatalDumpError("duplicate seed keys in seeds")
    seed_row = seed_mi.get_indexer(_mi(st, K)).astype(np.int64)

    # terminal branches
    tip_mi = _mi(ft, K, "tip_index")
    if not tip_mi.is_unique:
        raise FatalDumpError("duplicate (seed, tip_index) in first_tracks")
    tip_row = state_mi.get_indexer(tip_mi).astype(np.int64)

    stop = st["stop_result"].to_numpy()
    term = np.full(n, schema.TERM_NONE, dtype=np.int8)
    term[stop == schema.DROP] = schema.TERM_DROP
    leaf = n_children == 0
    term[leaf & (stop == schema.CONTINUE)] = schema.TERM_LOST   # overwritten below if a tip
    term[leaf & (stop == schema.KEEP)] = schema.TERM_LOST       # a Keep that CKF did not return
    ok_tip = tip_row >= 0
    end = ft["end_type"].to_numpy()
    term[tip_row[ok_tip]] = np.where(end[ok_tip] == schema.END_KEEP, schema.TERM_KEEP, schema.TERM_NATURAL)

    # selection per terminal branch
    cand_tip = tip_mi.get_indexer(_mi(ca, K, "first_tip")).astype(np.int64)
    cand_final = resolve_final_selection(dump)
    tip_sel = np.zeros(len(ft), dtype=np.int8)
    good = cand_tip >= 0
    np.maximum.at(tip_sel, cand_tip[good], cand_final[good])
    self_sel = np.zeros(n, dtype=np.int8)
    self_sel[tip_row[ok_tip]] = tip_sel[ok_tip]

    return Structure(parent_row=parent_row, missing_parent=missing_parent, depth=depth,
                     n_children=n_children, seed_row=seed_row, term=term, tip_row=tip_row,
                     cand_tip=cand_tip, cand_final=cand_final, tip_sel=tip_sel, self_sel=self_sel)


def aggregate_subtrees(s: Structure) -> dict[str, np.ndarray]:
    """Bottom-up sums over each row's subtree (row itself included for terminal counts)."""
    n = len(s.term)
    out = {
        "n_desc_terminal": (s.term != schema.TERM_NONE).astype(np.int32),
        "n_desc_selected": s.self_sel.astype(np.int32),
        "n_desc_drop": (s.term == schema.TERM_DROP).astype(np.int32),
        "n_desc_keep": (s.term == schema.TERM_KEEP).astype(np.int32),
        "n_desc_natural": (s.term == schema.TERM_NATURAL).astype(np.int32),
        "n_desc_lost": (s.term == schema.TERM_LOST).astype(np.int32),
        "n_desc_states": np.zeros(n, dtype=np.int32),   # strict descendants: CKF work saved by stopping here
        "height": np.zeros(n, dtype=np.int32),          # longest path to a leaf
    }
    sums = [k for k in out if k.startswith("n_desc_") and k != "n_desc_states"]
    valid = s.depth >= 0
    if not valid.any():
        return out
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(s.depth[rows], kind="stable")]
    d = s.depth[rows]
    for level in range(int(d.max()), 0, -1):
        lo, hi = np.searchsorted(d, level, "left"), np.searchsorted(d, level, "right")
        r = rows[lo:hi]
        p = s.parent_row[r]
        for k in sums:
            np.add.at(out[k], p, out[k][r])
        np.add.at(out["n_desc_states"], p, out["n_desc_states"][r] + 1)
        np.maximum.at(out["height"], p, out["height"][r] + 1)
    return out


def derive_labels(dump: Dump, s: Structure) -> pd.DataFrame:
    agg = aggregate_subtrees(s)
    stop = dump.states["stop_result"].to_numpy()
    eligible = stop == schema.CONTINUE
    final_selected = agg["n_desc_selected"] > 0
    nterm = agg["n_desc_terminal"]
    ev_dk = (nterm > 0) & (agg["n_desc_drop"] + agg["n_desc_keep"] == nterm)
    ev_d = (nterm > 0) & (agg["n_desc_drop"] == nterm)

    def corbin(eventually):
        y = np.full(len(stop), -1, dtype=np.int8)
        y[eligible & eventually & ~final_selected] = 1
        y[eligible & ~eventually & final_selected] = 0
        return y

    lab = pd.DataFrame({
        "eligible": eligible.astype(np.int8),
        "y_desc": (~final_selected).astype(np.int8),
        "existing_stop": (~eligible).astype(np.int8),
        "final_selected": final_selected.astype(np.int8),
        "eventually_stop_dk": ev_dk.astype(np.int8),
        "eventually_stop_d": ev_d.astype(np.int8),
        "y_corbin_dk": corbin(ev_dk),
        "y_corbin_d": corbin(ev_d),
        "term": s.term,
        "depth": s.depth,
    })
    for k, v in agg.items():
        lab[k] = v
    return lab
