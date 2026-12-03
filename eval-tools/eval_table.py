#!/usr/bin/env python3
"""Summarize a branch-stopper eval scan (IDPVM + perfmon) into a CSV.

Usage: python3 eval_table.py RESULTS_DIR -o table.csv [--timing-err 0.07]

RESULTS_DIR holds one task_<cutoff>_<threshold>/ directory per job, each with
IDPVM.root and perfmonmt_RAWtoALL.json.tar.gz. Differences (d*) are relative to
task_<cutoff>_none. A missing or unreadable IDPVM.root leaves that task's physics
columns empty (and, if it's the baseline's, the physics d* columns of its cutoff).
Uncertainties (first pass, all conservative):
  eff     binomial; difference treats the two runs as independent (upper bound)
  fakes   Poisson on the fake count; difference as independent
  dups    duplicate rate = particles with >=2 matched tracks / selected truth;
          Poisson on the count, difference as independent
  timing  flat relative error per job (--timing-err); ratio gets sqrt(2) times it
Needs PyROOT (uproot can't read TEfficiency here).
"""
import argparse, csv, json, math, os, tarfile
import ROOT

TRK = "SquirrelPlots/Tracks"


def counts(f, path):
    """(passed, total) summed over all bins of a TEfficiency."""
    e = f.Get(path)
    p, t = e.GetPassedHistogram(), e.GetTotalHistogram()
    return (sum(p.GetBinContent(i) for i in range(p.GetNcells())),
            sum(t.GetBinContent(i) for i in range(t.GetNcells())))


def tf_cpu_seconds(task_dir):
    """ActsTrackFindingAlg Execute CPU time (s) from the perfmon JSON."""
    with tarfile.open(os.path.join(task_dir, "perfmonmt_RAWtoALL.json.tar.gz")) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".json"))
        data = json.load(tar.extractfile(member))
    return data["componentLevel"]["Execute"]["ActsTrackFindingAlg"]["cpuTime"] / 1000.0


def read_idpvm(task_dir):
    """Physics counts from IDPVM.root, or None if the file is missing or unusable."""
    path = os.path.join(task_dir, "IDPVM.root")
    if not os.path.exists(path):
        print(f"WARNING: {path} missing; physics columns left empty")
        return None
    f = None
    try:
        f = ROOT.TFile.Open(path)  # raises OSError on unreadable files in recent PyROOT
        if not f or f.IsZombie():
            raise ValueError("cannot open file")
        matched, n_truth = counts(f, f"{TRK}/Efficiency/efficiency_vs_eta")
        n_fake, n_tracks = counts(f, f"{TRK}/FakeRate/fakerate_vs_eta")
        n_dup, n_dup_total = counts(f, f"{TRK}/Duplicate/duplicate_rate_vs_eta")
    except (OSError, ValueError, ReferenceError, AttributeError) as e:
        print(f"WARNING: {path} unusable ({e}); physics columns left empty")
        return None
    finally:
        if f:
            f.Close()
    return dict(n_tracks=n_tracks, n_truth=n_truth, matched=matched, n_fake=n_fake, n_dup=n_dup, n_dup_total=n_dup_total)


def read_task(task_dir):
    return dict(idpvm=read_idpvm(task_dir), tf_cpu_s=tf_cpu_seconds(task_dir))


def physics_columns(t, b):
    """Per-task physics columns; differences only if the baseline also has IDPVM."""
    N = t["n_truth"]
    eff = t["matched"] / N
    eff_err = math.sqrt(eff * (1 - eff) / N)
    fr = t["n_fake"] / t["n_tracks"]
    fr_err = math.sqrt(t["n_fake"]) / t["n_tracks"]
    dr = t["n_dup"] / t["n_dup_total"]
    dr_err = math.sqrt(t["n_dup"]) / t["n_dup_total"]
    row = {
        "n_tracks": int(t["n_tracks"]), "n_truth": int(N),
        "eff": eff, "eff_err": eff_err,
        "n_fake": int(t["n_fake"]), "fake_rate": fr, "fake_rate_err": fr_err,
        "n_dup": int(t["n_dup"]), "dup_rate": dr, "dup_rate_err": dr_err,
    }
    if b is not None:
        eff_b = b["matched"] / b["n_truth"]
        eff_err_b = math.sqrt(eff_b * (1 - eff_b) / b["n_truth"])
        fr_b = b["n_fake"] / b["n_tracks"]
        fr_err_b = math.sqrt(b["n_fake"]) / b["n_tracks"]
        dr_b = b["n_dup"] / b["n_dup_total"]
        dr_err_b = math.sqrt(b["n_dup"]) / b["n_dup_total"]
        row.update({
            "d_eff": eff - eff_b, "d_eff_err": math.hypot(eff_err, eff_err_b),  # assume uncorrelated errors
            "d_fake_rate": fr - fr_b, "d_fake_rate_err": math.hypot(fr_err, fr_err_b),
            "d_dup_rate": dr - dr_b, "d_dup_rate_err": math.hypot(dr_err, dr_err_b),
        })
    return row


FIELDS = ["cutoff", "threshold", "n_tracks", "n_truth",
          "eff", "eff_err", "d_eff", "d_eff_err",
          "n_fake", "fake_rate", "fake_rate_err", "d_fake_rate", "d_fake_rate_err",
          "n_dup", "dup_rate", "dup_rate_err", "d_dup_rate", "d_dup_rate_err",
          "tf_cpu_s", "tf_cpu_err_s", "tf_cpu_ratio", "tf_cpu_ratio_err"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("-o", "--output", default="eval_table.csv")
    ap.add_argument("--timing-err", type=float, default=0.07,
                    help="relative timing uncertainty per job (default 0.07)")
    args = ap.parse_args()

    tasks = {}
    for name in os.listdir(args.results_dir):
        if name.startswith("task_"):
            _, cutoff, thr = name.split("_", 2)
            tasks[(int(cutoff), thr)] = read_task(os.path.join(args.results_dir, name))

    def order(key):
        return (key[0], -1.0 if key[1] == "none" else float(key[1]))

    rows = []
    for cutoff, thr in sorted(tasks, key=order):
        t, b = tasks[(cutoff, thr)], tasks.get((cutoff, "none"))
        if b is None:
            print(f"WARNING: no task_{cutoff}_none baseline; difference columns left empty")
        row = {"cutoff": cutoff, "threshold": thr,
               "tf_cpu_s": t["tf_cpu_s"], "tf_cpu_err_s": args.timing_err * t["tf_cpu_s"]}
        if t["idpvm"] is not None:
            row.update(physics_columns(t["idpvm"], b["idpvm"] if b else None))
        if b is not None:
            ratio = t["tf_cpu_s"] / b["tf_cpu_s"]
            row.update({"tf_cpu_ratio": ratio, "tf_cpu_ratio_err": ratio * math.sqrt(2) * args.timing_err})
        rows.append(row)

    with open(args.output, "w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
