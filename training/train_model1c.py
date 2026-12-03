#!/usr/bin/env python3
"""Train Corbin's Model 1C (GRU H32 branch stopper) on athena label-builder datasets.

    python train_model1c.py --train A.h5 B.h5 --val V.h5 --test T.h5 -o runs/model1c

Defaults follow Corbin's report: GRU hidden 32, Adam lr 1e-3, BCE (mean over target
rows), max 30 epochs, seed 123, TRAIN-only clip+standardize preprocessing, threshold
0.999 at inference. Differences: label `y_desc` by default, every TRAIN target is used
(he sampled 1/128 for cost; see --train-target-fraction), batches are root->leaf paths.

Long runs (batch jobs with a wall-clock cap): `--max-time 3:30` stops cleanly at an
epoch boundary when another epoch would not fit, and still runs the final evaluation;
`--resume` continues an interrupted or time-capped run in the same output directory.

The TEST file is only read for the final evaluation with the best (lowest val_loss)
checkpoint; nothing is fitted or selected on it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# arguments that may change between the original run and a --resume
# (not patience: EarlyStopping restores its own patience from the checkpoint)
RUNTIME_ARGS = ("resume", "max_epochs", "max_time", "threads", "accelerator", "progress_bar")


def parse_hm(text: str) -> float:
    """'H:MM' or 'H:MM:SS' or plain hours ('3.5') -> seconds."""
    parts = text.split(":")
    if len(parts) == 1:
        return float(parts[0]) * 3600
    if len(parts) not in (2, 3):
        raise ValueError(f"bad --max-time {text!r}")
    h, m, *sec = (float(x) for x in parts)
    return h * 3600 + m * 60 + (sec[0] if sec else 0.0)


def check_resume(out: Path, args, digests: dict) -> str | None:
    """Returns an error message, or None if `out` can be resumed with these arguments."""
    if not out.is_dir():
        return f"--resume: output directory does not exist: {out}"
    last = out / "checkpoints" / "last.ckpt"
    saved = out / "run_config.json"
    if not last.is_file() or not saved.is_file():
        return f"--resume: {out} has no checkpoints/last.ckpt or run_config.json (nothing to resume)"
    old = json.loads(saved.read_text())
    new = {"args": {k: v for k, v in vars(args).items() if k not in RUNTIME_ARGS}, "inputs": digests}
    old_cmp = {"args": {k: v for k, v in old["args"].items() if k not in RUNTIME_ARGS},
               "inputs": old["inputs"]}
    if old_cmp != new:
        diff = sorted(k for k in set(old_cmp["args"]) | set(new["args"])
                      if old_cmp["args"].get(k) != new["args"].get(k))
        if old_cmp["inputs"] != new["inputs"]:
            diff.append("input file contents")
        return f"--resume: run configuration differs from {saved}: {diff}"
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs=2, required=True, metavar="H5", help="two TRAIN files")
    ap.add_argument("--val", required=True, metavar="H5")
    ap.add_argument("--test", required=True, metavar="H5")
    ap.add_argument("-o", "--output", required=True,
                    help="output directory (must not exist, unless --resume)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run in --output from checkpoints/last.ckpt; every argument "
                         "except the runtime ones (%s) and every input file must match" % ", ".join(RUNTIME_ARGS))
    ap.add_argument("--max-time", default=None, metavar="H:MM",
                    help="wall-clock budget for fitting; stop at the end of the last epoch that fits "
                         "(projected from the slowest epoch so far), then evaluate")
    ap.add_argument("--label", default="y_desc", choices=["y_desc", "y_corbin_dk", "y_corbin_d"])
    ap.add_argument("--features", default="corbin",
                    help="'corbin' (ITk equivalents of his 56), 'all', or a file with one name per line")
    ap.add_argument("--hidden-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512,
                    help="root->leaf paths per batch (about 8 targets per path at cutoff 1)")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on val_loss; 0 = off")
    ap.add_argument("--pos-weight", default="none",
                    help="'none', 'balanced' (n_neg/n_pos on TRAIN targets), or a number")
    ap.add_argument("--train-target-fraction", type=float, default=1.0,
                    help="deterministic per-row subsample of TRAIN targets (Corbin: 1/128)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--progress-bar", choices=("auto", "on", "off"), default="auto",
                    help="per-batch tqdm bar; 'auto' = only when stderr is a terminal (a log file gets "
                         "one summary line per epoch either way)")
    ap.add_argument("--allow-overlap", action="store_true",
                    help="skip the disjoint-(run,event) check (smoke tests only)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.output)
    if out.exists() and not args.resume:
        print(f"error: output directory exists: {out} (use --resume to continue it)", file=sys.stderr)
        return 2
    max_time = parse_hm(args.max_time) if args.max_time else None

    import lightning as L
    import numpy as np
    import torch
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    from model1c.data import feature_names_in, file_digest, resolve_features
    from model1c.datamodule import BranchDataModule
    from model1c.evaluate import evaluate_split, predict_rows
    from model1c.model import Model1C

    digests = {f: file_digest(f) for f in [*args.train, args.val, args.test]}
    if args.resume:
        err = check_resume(out, args, digests)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2

    if args.threads:
        torch.set_num_threads(args.threads)
    L.seed_everything(args.seed, workers=True)

    available = feature_names_in(args.train[0])
    for f in [args.train[1], args.val, args.test]:
        if feature_names_in(f) != available:
            print(f"error: feature_names differ between {args.train[0]} and {f}", file=sys.stderr)
            return 2
    features = resolve_features(args.features, available)

    dm = BranchDataModule(args.train, args.val, args.test, features, label=args.label,
                          batch_size=args.batch_size, train_target_fraction=args.train_target_fraction,
                          seed=args.seed, allow_overlap=args.allow_overlap)
    t0 = time.time()
    dm.setup()
    t_load = time.time() - t0

    pos_weight = None
    if args.pos_weight == "balanced":
        tr = dm.splits["train"]
        y = tr.label[dm.batchers["train"].target_mask]
        pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    elif args.pos_weight != "none":
        pos_weight = float(args.pos_weight)

    prep = json.dumps(dm.preprocessor.to_json(), indent=1)
    if args.resume:
        if (out / "preprocessing.json").read_text() != prep:
            print("error: --resume: preprocessing fitted now differs from preprocessing.json", file=sys.stderr)
            return 2
        resume_from = str(out / "checkpoints" / "last.ckpt")
        state_file = out / "fit_state.json"
        if state_file.is_file():
            st = json.loads(state_file.read_text())
            # a larger --max-epochs extends a run that stopped on max_epochs; early stopping is final
            if st["stop_reason"] == "early_stopping" or (
                    st["stop_reason"] == "max_epochs" and st["epochs"] >= args.max_epochs):
                resume_from = "done"
    else:
        out.mkdir(parents=True)
        (out / "preprocessing.json").write_text(prep)
        (out / "run_config.json").write_text(json.dumps({"args": vars(args), "inputs": digests}, indent=1))
        resume_from = None

    class TimeBudget(Callback):
        """Stop after the current epoch if the slowest epoch so far would not fit in the budget."""

        def __init__(self, budget_s: float):
            self.budget, self.t0, self.t_epoch, self.slowest = budget_s, None, None, 0.0
            self.stopped = False

        def on_train_start(self, trainer, pl_module):
            self.t0 = time.time()

        def on_train_epoch_start(self, trainer, pl_module):
            self.t_epoch = time.time()

        def on_validation_end(self, trainer, pl_module):
            # runs after validation inside the epoch; checkpoints for this epoch are saved here too
            if trainer.sanity_checking or self.t_epoch is None:
                return
            now = time.time()
            self.slowest = max(self.slowest, now - self.t_epoch)
            if now - self.t0 + self.slowest > self.budget and not trainer.should_stop:
                logging.getLogger("train_model1c").warning(
                    "--max-time: %.0f s used, next epoch (~%.0f s) would exceed %.0f s; stopping",
                    now - self.t0, self.slowest, self.budget)
                self.stopped = True
                trainer.should_stop = True

    class EpochSummary(Callback):
        """One log line per epoch (after validation), so a log file stays readable without the bar."""

        def on_train_epoch_start(self, trainer, pl_module):
            self.t_epoch = time.time()

        def on_train_epoch_end(self, trainer, pl_module):
            m = trainer.callback_metrics
            fmt = lambda k: f"{float(m[k]):.5f}" if k in m else "n/a"
            logging.getLogger("train_model1c").info(
                "epoch %d/%d: train_loss %s  val_loss %s  val_auroc %s  (%.0f s)",
                trainer.current_epoch + 1, trainer.max_epochs, fmt("train_loss"), fmt("val_loss"),
                fmt("val_auroc"), time.time() - self.t_epoch)

    progress_bar = {"on": True, "off": False, "auto": sys.stderr.isatty()}[args.progress_bar]
    model = Model1C(len(features), args.hidden_size, args.lr, pos_weight)
    ckpt = ModelCheckpoint(dirpath=out / "checkpoints", filename="epoch{epoch:02d}-val{val_loss:.5f}",
                           monitor="val_loss", mode="min", save_top_k=1, save_last=True,
                           auto_insert_metric_name=False)
    callbacks = [ckpt, EpochSummary()]
    early = None
    if args.patience > 0:
        early = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience)
        callbacks.append(early)
    budget = TimeBudget(max_time) if max_time else None
    if budget:
        callbacks.append(budget)
    trainer = L.Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator, devices=1,
                        deterministic=True, callbacks=callbacks,
                        logger=CSVLogger(out, name="logs"), log_every_n_steps=50,
                        enable_model_summary=True, enable_progress_bar=progress_bar)
    t0 = time.time()
    if resume_from == "done":
        # fitting already finished (e.g. killed during evaluation): only re-run the evaluation
        logging.getLogger("train_model1c").info("--resume: fit already complete, evaluating only")
        prev = json.loads((out / "fit_state.json").read_text())
        ckpt.best_model_path, ckpt.best_model_score = prev["best_checkpoint"], torch.tensor(prev["best_val_loss"])
    else:
        trainer.fit(model, datamodule=dm, ckpt_path=resume_from)
    t_fit = time.time() - t0
    epochs_done = prev["epochs"] if resume_from == "done" else trainer.current_epoch
    if resume_from == "done":
        stop_reason = prev["stop_reason"]
    elif budget is not None and budget.stopped:
        stop_reason = "max_time"
    elif early is not None and early.stopped_epoch > 0:
        stop_reason = "early_stopping"
    elif epochs_done >= args.max_epochs:
        stop_reason = "max_epochs"
    else:
        stop_reason = "interrupted"
    (out / "fit_state.json").write_text(json.dumps({
        "stop_reason": stop_reason, "epochs": epochs_done,
        "best_checkpoint": ckpt.best_model_path, "best_val_loss": float(ckpt.best_model_score)}, indent=1))
    history = []
    if args.resume and (out / "metrics.json").is_file():
        history = json.loads((out / "metrics.json").read_text()).get("attempts", [])
    history.append({"resumed": bool(args.resume), "fit_seconds": t_fit, "epochs_after": epochs_done,
                    "stop_reason": stop_reason})

    best = Model1C.load_from_checkpoint(ckpt.best_model_path)
    best.eval()
    torch.save({"state_dict": best.net.state_dict(), "features": features,
                "hidden_size": args.hidden_size}, out / "model1c_best.pt")

    pred_trainer = L.Trainer(accelerator=args.accelerator, devices=1, logger=False,
                             enable_progress_bar=False, enable_model_summary=False)
    results = {}
    for name in ("val", "test"):
        s = dm.splits[name]
        p = predict_rows(pred_trainer, best, dm.predict_loader(name), len(s))
        results[name] = evaluate_split(s, p)
        np.savez_compressed(out / f"predictions_{name}.npz", p_safe=p.astype(np.float32),
                            keys=s.keys, eligible=s.eligible, label=s.label)

    metrics = {
        "args": vars(args),
        "features": features,
        "inputs": digests,
        "data": dm.summary(),
        "pos_weight": pos_weight,
        "n_parameters": sum(p.numel() for p in best.net.parameters()),
        "best_checkpoint": ckpt.best_model_path,
        "best_val_loss": float(ckpt.best_model_score),
        "epochs_run": epochs_done,
        "stop_reason": stop_reason,
        "training_complete": stop_reason in ("early_stopping", "max_epochs"),
        "attempts": history,
        "seconds": {"load": t_load, "fit": t_fit},
        "versions": {"torch": torch.__version__, "lightning": L.__version__},
        "eval": results,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))

    if stop_reason == "max_time":
        print(f"\nstopped by --max-time after epoch {epochs_done}; "
              f"continue with the same command plus --resume")
    print(f"\nbest val_loss {metrics['best_val_loss']:.6f}  ({ckpt.best_model_path})")
    for name, r in results.items():
        print(f"\n[{name}] targets {r['n_targets']}  pos {r['positive_frac']:.3f}  "
              f"loss {r['loss']:.5f}  AUROC {r['auroc']:.4f}")
        print(f"  {'thr':>6} {'rowTPR':>7} {'rowFPR':>7} {'states saved':>13} {'sel lost':>9}")
        for t in r["per_threshold"]:
            print(f"  {t['threshold']:6.3f} {t['row_tpr']:7.4f} {t['row_fpr']:7.4f} "
                  f"{t['states_saved_frac']:13.4f} {t['selected_lost_frac']:9.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
