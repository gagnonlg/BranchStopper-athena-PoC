"""Build small synthetic dumps with the same tables/columns as the ROOT reader returns.

A seed is described as a dict:
  states: [(state_index, parent_index, stop_result), ...]   parent -1 = root; order = call order
  tips:   [(tip_index, end_type), ...]                      first_tracks
  cands:  [(first_tip, status, final_selected[, output_index]), ...]
  status: seed status (default OK)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from branchlabels import schema
from branchlabels.features import RAW
from branchlabels.reader import Dump

STATE_INT8 = {"stop_result", "stop_reason", "meas_type", "det_is_pixel", "det_barrel_ec"}
STATE_UINT8 = {"is_measurement", "is_outlier", "is_hole", "no_expected_hit", "has_material", "is_sensitive"}
STATE_INT16 = {"det_layer_disk", "det_eta_module", "det_phi_module"}
STATE_FLOAT = {"chi2", "state_chi2", "path_length", "x", "y", "z", "abs_cos_incidence", "cut_pt_min"} | {
    f"{w}_{p}" for w in ("pred", "filt", "pred_cov", "filt_cov") for p in ("loc0", "loc1", "phi", "theta", "qop")}

STATE_COLUMNS = ["state_index", "parent_index", "call_order", "stop_result", "stop_reason",
                 "measurement_index"] + [c for c in RAW if c not in ("stop_result",)]


def _state_dtype(c):
    if c in STATE_INT8:
        return np.int8
    if c in STATE_UINT8:
        return np.uint8
    if c in STATE_INT16:
        return np.int16
    if c in STATE_FLOAT:
        return np.float32
    return np.int32


DEFAULT_META = {
    "schema_version": 1, "algorithm": "ActsTrackFindingAlg", "ambi_strategy": schema.AMBI_DURING_TF,
    "num_measurements_cut_off": [3], "branch_dump_seed_fraction": 1,
}


def make_dump(seeds: list[dict], meta: dict | None = None, run=1, event=7, n_output_tracks=None,
              ambi_selected=None) -> Dump:
    m = dict(DEFAULT_META)
    m.update(meta or {})
    seed_rows, state_rows, ft_rows, cand_rows, meas_rows = [], [], [], [], []
    next_output = 0
    for iseed, sd in enumerate(seeds):
        key = dict(run=run, event=event, seed_type=sd.get("seed_type", 0), seed_index=sd.get("seed_index", iseed))
        states = sd.get("states", [])
        tips = sd.get("tips", [])
        seed_rows.append(dict(**key, status=sd.get("status", schema.SEED_OK), sampled=sd.get("sampled", 1),
                              brem_rerun=0, n_first_tracks=len(tips), n_states=len(states),
                              init_loc0=0.0, init_loc1=0.0, init_phi=0.1, init_theta=1.0, init_qop=0.001,
                              init_pt=1.0, init_eta=0.5))
        seed_rows[-1].update(sd.get("init", {}))
        if sd.get("sampled", 1):
            for mi in sd.get("seed_meas", [100 * iseed + k for k in range(3)]):
                meas_rows.append(dict(**key, measurement_index=mi))
        for order, (si, pi, stop) in enumerate(states):
            row = {c: 0 for c in STATE_COLUMNS}
            row.update(key)
            row.update(state_index=si, parent_index=pi, call_order=order, stop_result=stop,
                       stop_reason=0 if stop == schema.CONTINUE else schema.REASON_HOLES,
                       measurement_index=-1, n_meas=order + 1, ndf=2 * (order + 1), chi2=1.5 * (order + 1),
                       is_measurement=1, is_sensitive=1, meas_type=1, x=30.0 * (order + 1), y=0.0,
                       pred_theta=1.0, filt_theta=1.0, pred_qop=0.001, filt_qop=0.001,
                       pred_phi=0.1, filt_phi=0.1, cut_min_meas=7, cut_max_holes=1, cut_max_outliers=1,
                       cut_max_holes_outliers=-1, cut_pt_min=-1.0, abs_cos_incidence=0.9)
            for w in ("pred_cov", "filt_cov"):
                for p in ("loc0", "loc1", "phi", "theta", "qop"):
                    row[f"{w}_{p}"] = 0.01
            row.update(sd.get("state_overrides", {}).get(si, {}))
            state_rows.append(row)
        for tip, end in tips:
            ft_rows.append(dict(**key, tip_index=tip, end_type=end))
        for ci, c in enumerate(sd.get("cands", [])):
            tip, status, final = c[:3]
            out = c[3] if len(c) > 3 else (next_output if status == schema.CAND_ACCEPTED else -1)
            if status == schema.CAND_ACCEPTED and len(c) <= 3:
                next_output += 1
            cand_rows.append(dict(**key, first_tip=tip, candidate_index=ci, status=status,
                                  output_index=out, final_selected=final))

    def frame(rows, cols, dtypes):
        df = pd.DataFrame(rows, columns=cols)
        for c, t in dtypes.items():
            df[c] = df[c].astype(t)
        return df

    K = schema.SEED_KEY
    kt = {"run": np.uint64, "event": np.uint64, "seed_type": np.int32, "seed_index": np.int32}
    seeds_df = frame(seed_rows, K + ["status", "sampled", "brem_rerun", "n_first_tracks", "n_states",
                                     "init_loc0", "init_loc1", "init_phi", "init_theta", "init_qop",
                                     "init_pt", "init_eta"],
                     {**kt, "status": np.int8, "sampled": np.uint8, "brem_rerun": np.uint8,
                      "n_first_tracks": np.int32, "n_states": np.int32})
    states_df = frame(state_rows, K + STATE_COLUMNS, {**kt, **{c: _state_dtype(c) for c in STATE_COLUMNS}})
    ft_df = frame(ft_rows, K + ["tip_index", "end_type"], {**kt, "tip_index": np.int32, "end_type": np.int8})
    cand_df = frame(cand_rows, K + ["first_tip", "candidate_index", "status", "output_index", "final_selected"],
                    {**kt, "first_tip": np.int32, "candidate_index": np.int32, "status": np.int8,
                     "output_index": np.int32, "final_selected": np.int8})
    meas_df = frame(meas_rows, K + ["measurement_index"], {**kt, "measurement_index": np.int32})
    n_acc = int((cand_df["status"] == schema.CAND_ACCEPTED).sum())
    ev = pd.DataFrame(dict(run=[run], event=[event], n_seeds=[len(seeds_df)], n_states=[len(states_df)],
                           n_candidates=[len(cand_df)],
                           n_output_tracks=[n_acc if n_output_tracks is None else n_output_tracks],
                           n_duplicate_states=[0], n_unknown_tips=[0]))
    for c in ev.columns:
        ev[c] = ev[c].astype(np.uint64 if c in ("run", "event") else np.int64)
    return Dump(meta=m, seeds=seeds_df, seed_measurements=meas_df, states=states_df,
                first_tracks=ft_df, candidates=cand_df, event_info=ev, source="synthetic",
                ambi_selected=ambi_selected)


def concat_dumps(dumps: list[Dump]) -> Dump:
    return Dump(meta=dumps[0].meta, source="synthetic",
                **{t: pd.concat([getattr(d, t) for d in dumps], ignore_index=True) for t in schema.TREES})


C, D, K = schema.CONTINUE, schema.DROP, schema.KEEP
NAT, KEEP_END = schema.END_NATURAL, schema.END_KEEP
ACC, SEL_FAIL, SHARED = schema.CAND_ACCEPTED, schema.CAND_SELECTION_FAIL, schema.CAND_SHARED_REJECT
