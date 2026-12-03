"""Consistency checks on a dump. Each check returns human-readable problem strings.

run_checks() collects all of them; the CLI fails (non-zero exit) on any problem unless --no-strict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema
from .labels import Structure
from .reader import Dump


def _cutoff_is_one(meta: dict) -> bool:
    cut = meta.get("num_measurements_cut_off", [])
    return len(cut) > 0 and all(int(c) == 1 for c in cut)


def check_tree(dump: Dump, s: Structure) -> list[str]:
    st = dump.states
    p: list[str] = []
    stop = st["stop_result"].to_numpy()

    if s.missing_parent.any():
        p.append(f"{s.missing_parent.sum()} states whose parent_index is not a state of the same seed")
    unresolved = (s.depth < 0) & ~s.missing_parent
    if unresolved.any():
        p.append(f"{unresolved.sum()} states not reachable from a root (cycle or missing ancestor)")

    has_parent = s.parent_row >= 0
    co = st["call_order"].to_numpy()
    bad_order = has_parent & (co <= np.where(has_parent, co[np.maximum(s.parent_row, 0)], 0))
    if bad_order.any():
        p.append(f"{bad_order.sum()} states recorded before their parent (call_order)")

    stopped_with_children = (stop != schema.CONTINUE) & (s.n_children > 0)
    if stopped_with_children.any():
        p.append(f"{stopped_with_children.sum()} Drop/Keep states have children")

    if _cutoff_is_one(dump.meta) and (s.n_children > 1).any():
        p.append(f"numMeasurementsCutOff = 1 but {(s.n_children > 1).sum()} states have >1 child")

    if (s.seed_row < 0).any():
        p.append(f"{(s.seed_row < 0).sum()} states whose seed is not in the seeds tree")
    else:
        status = dump.seeds["status"].to_numpy()[s.seed_row]
        bad = ~np.isin(status, [schema.SEED_OK, schema.SEED_CKF_ERROR])
        if bad.any():
            p.append(f"{bad.sum()} states in seeds that never ran CKF (duplicate/no params/pt rejected)")
        sampled = dump.seeds["sampled"].to_numpy()[s.seed_row]
        if (sampled == 0).any():
            p.append(f"{(sampled == 0).sum()} states in unsampled seeds")

    lost = s.term == schema.TERM_LOST
    if lost.any() and (s.seed_row >= 0).all():
        status = dump.seeds["status"].to_numpy()[s.seed_row]
        bad_lost = lost & (status != schema.SEED_CKF_ERROR)
        if bad_lost.any():
            p.append(f"{bad_lost.sum()} leaf states are neither dropped nor returned by CKF "
                     "(outside CKF-error seeds)")
    return p


def check_tips(dump: Dump, s: Structure) -> list[str]:
    st, ft = dump.states, dump.first_tracks
    p: list[str] = []
    missing = s.tip_row < 0
    if missing.any():
        p.append(f"{missing.sum()} first_tracks tips are not states")
    r = s.tip_row[~missing]
    end = ft["end_type"].to_numpy()[~missing]
    stop = st["stop_result"].to_numpy()[r]
    if (s.n_children[r] > 0).any():
        p.append(f"{(s.n_children[r] > 0).sum()} first_tracks tips have children")
    if (stop == schema.DROP).any():
        p.append(f"{(stop == schema.DROP).sum()} first_tracks tips were dropped by the stopper")
    if ((end == schema.END_KEEP) & (stop != schema.KEEP)).any():
        p.append("Keep tips whose stop_result is not Keep")
    if ((end == schema.END_NATURAL) & (stop != schema.CONTINUE)).any():
        p.append("Natural tips whose stop_result is not Continue")
    if not np.isin(end, [schema.END_KEEP, schema.END_NATURAL]).all():
        p.append("unknown end_type values in first_tracks")
    is_tip = np.zeros(len(st), dtype=bool)
    is_tip[r] = True
    keep_not_tip = (st["stop_result"].to_numpy() == schema.KEEP) & ~is_tip
    if keep_not_tip.any() and (s.seed_row >= 0).all():
        status = dump.seeds["status"].to_numpy()[s.seed_row]
        n = (keep_not_tip & (status != schema.SEED_CKF_ERROR)).sum()
        if n:
            p.append(f"{n} Keep states not returned by CKF as first tracks")
    return p


def check_candidates(dump: Dump, s: Structure) -> list[str]:
    ca = dump.candidates
    p: list[str] = []
    if (s.cand_tip < 0).any():
        p.append(f"{(s.cand_tip < 0).sum()} candidates whose first_tip is not a first track")
    status = ca["status"].to_numpy()
    acc = status == schema.CAND_ACCEPTED
    out = ca["output_index"].to_numpy()
    if (acc & (out < 0)).any():
        p.append("accepted candidates without an output index")
    if ((~acc) & (s.cand_final == 1)).any():
        p.append("final-selected candidates that were not accepted")
    accepted = ca.loc[acc, ["run", "event", "output_index"]]
    if accepted.duplicated().any():
        p.append(f"{accepted.duplicated().sum()} duplicate output indices among accepted candidates")
    return p


def check_seeds_and_events(dump: Dump, s: Structure) -> list[str]:
    se, st, ft, ca, ev = dump.seeds, dump.states, dump.first_tracks, dump.candidates, dump.event_info
    K = schema.SEED_KEY
    p: list[str] = []

    # per-seed counters vs rows
    sampled = se[se["sampled"] == 1]
    n_states = st.groupby(K).size()
    n_ft = ft.groupby(K).size()
    idx = pd.MultiIndex.from_frame(sampled[K])
    rows_states = n_states.reindex(idx, fill_value=0).to_numpy()
    rows_ft = n_ft.reindex(idx, fill_value=0).to_numpy()
    if (rows_states != sampled["n_states"].to_numpy()).any():
        p.append("seeds.n_states does not match the number of state rows")
    if (rows_ft != sampled["n_first_tracks"].to_numpy()).any():
        p.append("seeds.n_first_tracks does not match the number of first_tracks rows")
    ok_no_tracks_with_ckf_error = (se["status"] == schema.SEED_CKF_ERROR) & (se["n_first_tracks"] > 0)
    if ok_no_tracks_with_ckf_error.any():
        p.append("CKF-error seeds with first tracks")

    # event_info counters
    for name, table, col in [("seeds", se, "n_seeds"), ("states", st, "n_states"),
                             ("candidates", ca, "n_candidates")]:
        counts = table.groupby(["run", "event"]).size()
        expect = ev.set_index(["run", "event"])[col]
        got = counts.reindex(expect.index, fill_value=0)
        if (got.to_numpy() != expect.to_numpy()).any() or len(counts) > len(expect):
            p.append(f"event_info.{col} does not match the {name} tree")
    if (ev["n_duplicate_states"] != 0).any():
        p.append(f"dumper reported duplicate states: {int(ev['n_duplicate_states'].sum())}")
    if (ev["n_unknown_tips"] != 0).any():
        p.append(f"dumper reported unknown tips: {int(ev['n_unknown_tips'].sum())}")

    # final selection vs output collection
    mode = dump.meta.get("ambi_strategy")
    full = float(dump.meta.get("branch_dump_seed_fraction", 1.0)) == 1.0
    acc = ca[ca["status"] == schema.CAND_ACCEPTED].groupby(["run", "event"]).size()
    sel = ca.assign(f=s.cand_final)[lambda d: d["f"] == 1].groupby(["run", "event"]).size()
    n_out = ev.set_index(["run", "event"])["n_output_tracks"]
    acc = acc.reindex(n_out.index, fill_value=0).to_numpy()
    sel = sel.reindex(n_out.index, fill_value=0).to_numpy()
    if mode == schema.AMBI_DURING_TF:
        bad = (acc != n_out.to_numpy()) if full else (acc > n_out.to_numpy())
        if bad.any():
            p.append(f"DURING_TF: accepted candidates do not match n_output_tracks in {bad.sum()} events")
    elif mode == schema.AMBI_END_OF_TF:
        bad = (sel != n_out.to_numpy()) if full else (sel > n_out.to_numpy())
        if bad.any():
            p.append(f"END_OF_TF: selected candidates do not match n_output_tracks in {bad.sum()} events")
    elif mode == schema.AMBI_OUTSIDE_TF and dump.ambi_selected is not None and full:
        amb = dump.ambi_selected.groupby(["run", "event"]).size().reindex(n_out.index, fill_value=0).to_numpy()
        if (amb != sel).any():
            p.append("OUTSIDE_TF: ambiguity-kept tracks do not all match accepted candidates")
    return p


def check_values(dump: Dump) -> list[str]:
    st = dump.states
    p = []
    fl = st.select_dtypes(include=[np.floating])
    bad = {c: int(n) for c, n in (~np.isfinite(fl)).sum().items() if n}
    if bad:
        p.append(f"non-finite values in states: {bad}")
    return p


def run_checks(dump: Dump, s: Structure) -> list[str]:
    problems = []
    for check in (check_tree, check_tips, check_candidates, check_seeds_and_events):
        problems += check(dump, s)
    problems += check_values(dump)
    return problems
