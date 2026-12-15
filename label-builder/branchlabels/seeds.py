"""Per-seed table for a seed-filter model: one row per seed, label = "this seed ended in a final track".

A seed filter decides once per seed, after the seed parameter estimate and before the CKF
(TrackFindingAlg::findTracks, after setSeedInit). It may only use information available there:

* `base` features: exactly the values in BranchStopperML::SeedContext (seed type, initial
  parameters, number of seed measurements). They are already computed in athena with the
  same float rounding as the dump.
* `context` features: how the seed's measurements are shared with other seeds of the same event
  (all seed types, duplicates included). Computable in athena with one pass over the seed
  containers before the seed loop, but not implemented in C++ yet. Requires every seed of
  the event to be sampled (branchDumpSeedFraction = 1).

Never derive features from the `states` tree: those only exist after the CKF ran.

Labels (per seed; -1 where `trainable` = 0):
  trainable    = sampled and status == OK (the seed was run through the CKF and fully recorded)
  y_selected   = 1 if any candidate of the seed is in the final track collection (post-ambiguity:
                 DURING_TF directly, END_OF_TF via the in-alg solver, OUTSIDE_TF via --ambi)
  y_safe       = 1 - y_selected (safe to skip; same convention as the branch stopper's p_safe)
Plus raw counts: n_states (first-pass CKF states = work a filter would save), n_first_tracks,
n_candidates, n_accepted, n_selected, brem_rerun, status, sampled.

The labels are order-dependent through skipDuplicateSeeds and the DURING_TF shared-hit cut:
dropping a seed can let a later duplicate recover its track. Offline loss estimates from these
labels are therefore pessimistic; apply mode is the real test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema
from .labels import FatalDumpError, resolve_final_selection
from .reader import Dump

BASE_FEATURES = [
    "seed_type", "n_seed_meas",
    "init_loc0", "init_loc1", "init_phi", "init_theta", "init_qop", "init_pt", "init_eta",
    "abs_init_eta", "log_init_pt", "init_charge", "abs_init_loc0",
]
CONTEXT_FEATURES = ["ctx_n_seeds_sharing", "ctx_max_meas_users", "ctx_frac_meas_shared"]
CATEGORICAL = ["seed_type"]

LABEL_COLUMNS = ["trainable", "y_selected", "y_safe", "status", "sampled", "brem_rerun", "n_states",
                 "n_first_tracks", "n_candidates", "n_accepted", "n_selected"]


def _seed_codes(df: pd.DataFrame, seed_mi: pd.MultiIndex, what: str) -> np.ndarray:
    codes = seed_mi.get_indexer(pd.MultiIndex.from_arrays([df[c].to_numpy() for c in schema.SEED_KEY]))
    if (codes < 0).any():
        raise FatalDumpError(f"{(codes < 0).sum()} {what} rows have no matching seed")
    return codes


def context_features(dump: Dump, seed_mi: pd.MultiIndex) -> pd.DataFrame:
    """Measurement sharing between seeds of the same event. Needs all seeds sampled."""
    se = dump.seeds
    n = len(se)
    if (se["sampled"].to_numpy() == 0).any():
        raise FatalDumpError("context features need every seed sampled (branchDumpSeedFraction = 1); "
                             "use --no-context for sampled dumps")
    sm = dump.seed_measurements
    seed = _seed_codes(sm, seed_mi, "seed_measurements")
    meas = sm["measurement_index"].to_numpy().astype(np.int64)
    ok = meas >= 0
    # distinct (seed, event, measurement) triples; a measurement is global per event
    ev = sm["event"].to_numpy().astype(np.int64)
    run = sm["run"].to_numpy().astype(np.int64)
    pairs = pd.DataFrame({"seed": seed[ok], "run": run[ok], "event": ev[ok], "meas": meas[ok]}).drop_duplicates()
    users = pairs.groupby(["run", "event", "meas"]).seed.transform("size").to_numpy()
    pairs = pairs.assign(users=users)

    max_users = np.zeros(n, dtype=np.int64)
    np.maximum.at(max_users, pairs.seed.to_numpy(), pairs.users.to_numpy())
    n_meas = np.bincount(pairs.seed.to_numpy(), minlength=n)
    n_shared = np.bincount(pairs.seed.to_numpy(), weights=(pairs.users.to_numpy() > 1), minlength=n)
    frac = np.divide(n_shared, n_meas, out=np.zeros(n), where=n_meas > 0)

    shared = pairs[pairs.users > 1][["seed", "run", "event", "meas"]]
    j = shared.merge(shared, on=["run", "event", "meas"])
    j = j[j.seed_x != j.seed_y][["seed_x", "seed_y"]].drop_duplicates()
    n_sharing = np.bincount(j.seed_x.to_numpy(), minlength=n)

    return pd.DataFrame({
        "ctx_n_seeds_sharing": n_sharing.astype(np.float32),
        "ctx_max_meas_users": np.maximum(max_users - 1, 0).astype(np.float32),  # other seeds on the busiest meas
        "ctx_frac_meas_shared": frac.astype(np.float32),
    })


def build_seed_table(dump: Dump, context: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (features, keys, labels), one row per dump.seeds row, in dump order."""
    se, ca, sm = dump.seeds, dump.candidates, dump.seed_measurements
    K = schema.SEED_KEY
    n = len(se)
    seed_mi = pd.MultiIndex.from_arrays([se[c].to_numpy() for c in K])
    if not seed_mi.is_unique:
        raise FatalDumpError("duplicate seed keys in seeds")

    # candidates -> per-seed counts
    final = resolve_final_selection(dump)
    cseed = _seed_codes(ca, seed_mi, "candidates")
    n_cand = np.bincount(cseed, minlength=n)
    n_acc = np.bincount(cseed, weights=ca["status"].to_numpy() == schema.CAND_ACCEPTED, minlength=n)
    n_sel = np.bincount(cseed, weights=final == 1, minlength=n)

    status = se["status"].to_numpy()
    sampled = se["sampled"].to_numpy()
    trainable = (sampled == 1) & (status == schema.SEED_OK)
    if (n_cand[~trainable] > 0).any():
        raise FatalDumpError("candidates recorded for seeds that are not OK or not sampled")
    y_sel = np.where(trainable, (n_sel > 0).astype(np.int8), -1).astype(np.int8)
    y_safe = np.where(trainable, 1 - y_sel, -1).astype(np.int8)

    labels = pd.DataFrame({
        "trainable": trainable.astype(np.int8),
        "y_selected": y_sel,
        "y_safe": y_safe,
        "status": status.astype(np.int8),
        "sampled": sampled.astype(np.int8),
        "brem_rerun": se["brem_rerun"].to_numpy().astype(np.int8),
        "n_states": se["n_states"].to_numpy().astype(np.int32),
        "n_first_tracks": se["n_first_tracks"].to_numpy().astype(np.int32),
        "n_candidates": n_cand.astype(np.int32),
        "n_accepted": n_acc.astype(np.int32),
        "n_selected": n_sel.astype(np.int32),
    })

    # base features: same values as BranchStopperML::SeedContext (nSeedMeas counts every
    # measurement of every space point, including ones without a valid index)
    n_seed_meas = np.bincount(_seed_codes(sm, seed_mi, "seed_measurements"), minlength=n)
    f = pd.DataFrame({
        "seed_type": se["seed_type"].to_numpy().astype(np.float32),
        "n_seed_meas": n_seed_meas.astype(np.float32),
    })
    for c in ("init_loc0", "init_loc1", "init_phi", "init_theta", "init_qop", "init_pt", "init_eta"):
        f[c] = se[c].to_numpy().astype(np.float32)
    pt = f["init_pt"].to_numpy(np.float64)
    f["abs_init_eta"] = np.abs(f["init_eta"]).astype(np.float32)
    f["log_init_pt"] = np.log(np.maximum(pt, 1e-3)).astype(np.float32)   # pt in MeV; 0 for seeds without params
    f["init_charge"] = np.sign(f["init_qop"]).astype(np.float32)
    f["abs_init_loc0"] = np.abs(f["init_loc0"]).astype(np.float32)
    if context:
        f = pd.concat([f, context_features(dump, seed_mi)], axis=1)

    keys = se[K].copy().reset_index(drop=True)
    return f, keys, labels


class SeedSummary:
    def __init__(self):
        self.c: dict[str, float] = {}
        self.meta: dict = {}
        self.source = ""

    def _add(self, k, v):
        self.c[k] = self.c.get(k, 0) + float(v)

    def add(self, dump: Dump, labels: pd.DataFrame, keys: pd.DataFrame) -> None:
        self.meta, self.source = dump.meta, dump.source
        self._add("events", len(dump.event_info))
        self._add("seeds", len(labels))
        for name, v in (("ok", schema.SEED_OK), ("duplicate", schema.SEED_DUPLICATE),
                        ("no_params", schema.SEED_NO_PARAMS), ("pt_rejected", schema.SEED_PT_REJECTED),
                        ("ckf_error", schema.SEED_CKF_ERROR)):
            self._add(f"status_{name}", (labels.status == v).sum())
        self._add("unsampled", (labels.sampled == 0).sum())
        tr = labels[labels.trainable == 1]
        st = keys.seed_type.to_numpy()[labels.trainable.to_numpy() == 1]
        for t in np.unique(st):
            sub = tr[st == t]
            self._add(f"type{t}_trainable", len(sub))
            self._add(f"type{t}_selected", (sub.y_selected == 1).sum())
            self._add(f"type{t}_states", sub.n_states.sum())
            self._add(f"type{t}_states_safe", sub.n_states[sub.y_safe == 1].sum())

    def to_dict(self) -> dict:
        c = self.c
        types = sorted({int(k[4:k.index("_")]) for k in c if k.startswith("type")})
        tot_states = sum(c[f"type{t}_states"] for t in types)
        out = {
            "source": self.source,
            "events": int(c.get("events", 0)),
            "seeds": int(c.get("seeds", 0)),
            "status": {k[7:]: int(v) for k, v in c.items() if k.startswith("status_")},
            "unsampled": int(c.get("unsampled", 0)),
            "num_measurements_cut_off": self.meta.get("num_measurements_cut_off"),
            "by_seed_type": {},
        }
        for t in types:
            n = c[f"type{t}_trainable"]
            out["by_seed_type"][str(t)] = {
                "trainable": int(n),
                "selected": int(c[f"type{t}_selected"]),
                "selected_frac": c[f"type{t}_selected"] / n if n else float("nan"),
                "states": int(c[f"type{t}_states"]),
                "share_of_all_states": c[f"type{t}_states"] / tot_states if tot_states else float("nan"),
            }
        safe = sum(c[f"type{t}_states_safe"] for t in types)
        out["safe_seed_state_share"] = safe / tot_states if tot_states else float("nan")  # perfect-filter ceiling
        return out
