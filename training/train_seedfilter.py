#!/usr/bin/env python3
"""Baseline seed-filter model: per-seed MLP on the seed table from label-builder/build_seed_table.py.

  python train_seedfilter.py --data seeds_*.h5 -o runs/sf_base --features base
  python train_seedfilter.py --data seeds_*.h5 -o runs/sf_ctx  --features all
  python train_seedfilter.py --train a.h5 b.h5 --val v.h5 --test t.h5 -o runs/sf   # explicit split

Predicts p_safe = P(seed does NOT end in a final track); a seed is skipped if p_safe > thr.
With --data, events are split into train/val/test by a hash of (run, event), so the split is
stable across files and runs. With --train/--val/--test, the split is by file (same files as model1c
gives paired comparisons); the files must not share events. Writes metrics.json (AUC, single-feature AUCs, working-point table) and model.pt.

Working-point table, on TEST trainable seeds:
  drop_frac     fraction of seeds skipped
  states_saved  fraction of first-pass CKF states owned by skipped seeds (upper bound on CKF savings:
                ignores duplicates that would now run and the cost of the parameter estimate)
  sel_lost      fraction of selected (final) tracks whose seed is skipped (pessimistic: a duplicate
                seed may recover the track)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import h5py
import numpy as np
import torch
from torch import nn

THRESHOLDS = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
BASE = ["seed_type", "n_seed_meas", "init_loc0", "init_loc1", "init_phi", "init_theta", "init_qop", "init_pt",
        "init_eta", "abs_init_eta", "log_init_pt", "init_charge", "abs_init_loc0"]
LABELS = ["y_safe", "n_states", "trainable"]


def load(paths: list[str], features: str):
    Xs, ys, ss, ts, evs, fi, names = [], [], [], [], [], [], None
    for k, p in enumerate(paths):
        with h5py.File(p) as h:
            n = [x.decode() for x in h["feature_names"][:]]
            if names is None:
                names = n
            elif n != names:
                raise ValueError(f"{p}: feature names differ from {paths[0]}")
            tr = h["labels/trainable"][:] == 1
            Xs.append(h["features"][:][tr])
            ys.append(h["labels/y_safe"][:][tr])
            ss.append(h["labels/n_states"][:][tr])
            ts.append(h["keys/seed_type"][:][tr])
            evs.append(np.stack([h["keys/run"][:][tr], h["keys/event"][:][tr]], 1).astype(np.uint64))
            fi.append(np.full(int(tr.sum()), k))
    if features == "base":
        cols = BASE
    elif features == "all":
        cols = names
    else:
        cols = features.split(",")
    missing = [c for c in cols if c not in names]
    if missing:
        raise ValueError(f"features not in the table: {missing}")
    idx = [names.index(c) for c in cols]
    X = np.concatenate(Xs)[:, idx].astype(np.float32)
    return (X, np.concatenate(ys).astype(np.float32), np.concatenate(ss), np.concatenate(ts), np.concatenate(evs),
            np.concatenate(fi), cols)


def split_events(ev: np.ndarray, val_frac: float, test_frac: float, seed: int):
    uniq = np.unique(ev, axis=0)
    h = np.array([hashlib.sha256(f"{seed}:{r}:{e}".encode()).hexdigest() for r, e in uniq])
    order = uniq[np.argsort(h)]
    n = len(order)
    n_test = max(1, round(test_frac * n))
    n_val = max(1, round(val_frac * n))
    if n_test + n_val >= n:
        raise ValueError(f"only {n} events: not enough for train/val/test")
    part = {tuple(e): 2 for e in order[:n_test]}
    part.update({tuple(e): 1 for e in order[n_test:n_test + n_val]})
    return np.array([part.get(tuple(e), 0) for e in ev])


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    # average ranks over ties
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def working_points(p, y, states, stype, thresholds=THRESHOLDS):
    sel = y == 0
    rows = []
    for thr in thresholds:
        drop = p > thr
        r = {"thr": thr, "drop_frac": float(drop.mean()),
             "states_saved": float(states[drop].sum() / states.sum()),
             "sel_lost": float((drop & sel).sum() / max(sel.sum(), 1)), "sel_lost_n": int((drop & sel).sum())}
        for t in np.unique(stype):
            m = stype == t
            r[f"type{t}_sel_lost"] = float((drop & sel & m).sum() / max((sel & m).sum(), 1))
            r[f"type{t}_drop_frac"] = float(drop[m].mean())
        rows.append(r)
    return rows


class MLP(nn.Module):
    def __init__(self, n_in, hidden, layers):
        super().__init__()
        mods, d = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        mods.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", help="seed-table h5 files, split by event hash")
    ap.add_argument("--train", nargs="+", help="explicit split: TRAIN seed-table files (with --val, --test)")
    ap.add_argument("--val", nargs="+")
    ap.add_argument("--test", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--features", default="base", help="base | all | comma-separated list")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    explicit = [args.train, args.val, args.test]
    if bool(args.data) == any(x is not None for x in explicit) or (not args.data and None in explicit):
        ap.error("give either --data, or all of --train/--val/--test")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.output, exist_ok=True)

    if args.data:
        X, y, states, stype, ev, _, cols = load(args.data, args.features)
        part = split_events(ev, args.val_frac, args.test_frac, args.seed)
    else:
        files = args.train + args.val + args.test
        if len(set(map(os.path.realpath, files))) != len(files):
            raise ValueError("a file is listed twice in --train/--val/--test")
        X, y, states, stype, ev, fi, cols = load(files, args.features)
        bounds = np.cumsum([len(args.train), len(args.val)])
        part = np.where(fi < bounds[0], 0, np.where(fi < bounds[1], 1, 2))
        ev_part = np.unique(np.column_stack([ev, part.astype(np.uint64)]), axis=0)   # distinct (run, event, part)
        evs, counts = np.unique(ev_part[:, :2], axis=0, return_counts=True)
        if (counts > 1).any():
            raise ValueError(f"{(counts > 1).sum()} events appear in more than one of train/val/test, "
                             f"e.g. (run, event) = {tuple(evs[counts > 1][0])}")
    tr, va, te = part == 0, part == 1, part == 2

    # TRAIN-only preprocessing: clip to TRAIN range, standardize; binary columns pass through
    lo, hi = X[tr].min(0), X[tr].max(0)
    Xc = np.clip(X, lo, hi)
    binary = np.array([set(np.unique(X[tr, j])) <= {0.0, 1.0} for j in range(X.shape[1])])
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0)
    mu[binary], sd[binary] = 0.0, 1.0
    sd[sd == 0] = 1.0
    Xn = ((Xc - mu) / sd).astype(np.float32)

    model = MLP(X.shape[1], args.hidden, args.layers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(Xn[tr]), torch.from_numpy(y[tr])
    Xv, yv = torch.from_numpy(Xn[va]), torch.from_numpy(y[va])
    best, best_state, bad, history = float("inf"), None, 0, []
    g = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for epoch in range(args.max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xv), yv).item()
        history.append({"epoch": epoch, "train_loss": tot / len(Xt), "val_loss": vl})
        print(f"epoch {epoch}: train {tot / len(Xt):.4f} val {vl:.4f}", flush=True)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(Xn))).numpy()

    single = {}
    for j, c in enumerate(cols):
        a = auc(X[te, j], y[te])
        single[c] = max(a, 1 - a) if np.isfinite(a) else a
    sss_ref = None
    if (stype[te] == 1).any():
        sss_ref = working_points((stype[te] == 1).astype(float), y[te], states[te], stype[te], [0.5])[0]
        sss_ref["thr"] = "drop all SSS"
    n_ev = lambda m: int(len(np.unique(ev[m], axis=0)))
    metrics = {
        "args": vars(args), "features": cols, "train_seconds": time.time() - t0,
        "events": {"train": n_ev(tr), "val": n_ev(va), "test": n_ev(te)},
        "seeds": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "test_safe_frac": float(y[te].mean()),
        "test_auc": auc(p[te], y[te]), "val_auc": auc(p[va], y[va]),
        "test_auc_by_type": {str(t): auc(p[te & (stype == t)], y[te & (stype == t)]) for t in np.unique(stype)},
        "single_feature_test_auc": dict(sorted(single.items(), key=lambda kv: -np.nan_to_num(kv[1]))),
        "working_points": working_points(p[te], y[te], states[te], stype[te]),
        "reference_drop_all_sss": sss_ref,
        "history": history,
    }
    with open(os.path.join(args.output, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    torch.save({"state_dict": model.state_dict(), "features": cols, "clip_lo": lo, "clip_hi": hi, "mean": mu,
                "std": sd, "hidden": args.hidden, "layers": args.layers}, os.path.join(args.output, "model.pt"))

    print(f"\nTEST: {metrics['events']['test']} events, {metrics['seeds']['test']} seeds, "
          f"AUC {metrics['test_auc']:.4f}  (by type {metrics['test_auc_by_type']})")
    print(f"{'thr':>12} {'drop':>7} {'states':>7} {'sel_lost':>9} {'n':>5} {'PPP_lost':>9} {'SSS_lost':>9}")
    for r in metrics["working_points"] + ([sss_ref] if sss_ref else []):
        print(f"{str(r['thr']):>12} {r['drop_frac']:7.3f} {r['states_saved']:7.3f} {r['sel_lost']:9.4f} "
              f"{r['sel_lost_n']:5d} {r.get('type0_sel_lost', float('nan')):9.4f} {r.get('type1_sel_lost', float('nan')):9.4f}")


if __name__ == "__main__":
    main()
