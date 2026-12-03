#!/usr/bin/env python3
"""Export a Model 1C training run to the JSON file read by the athena branch stopper.

    python export_model1c.py RUN_DIR -o model1c.json [--h5 some_labels.h5]

--h5 adds real root->leaf paths (with their row keys) to the reference
sequences, so the athena shadow mode can be compared row by row with PyTorch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="training output directory (model1c_best.pt, preprocessing.json)")
    ap.add_argument("-o", "--output", required=True, help="JSON file to write")
    ap.add_argument("--h5", default=None, help="label-builder file to take reference paths from")
    ap.add_argument("--n-h5-paths", type=int, default=8)
    ap.add_argument("--n-synthetic", type=int, default=4)
    ap.add_argument("--synthetic-length", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--force", action="store_true", help="overwrite the output file")
    args = ap.parse_args(argv)

    out = Path(args.output)
    if out.exists() and not args.force:
        print(f"error: {out} exists (use --force)", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model1c.export import export_run, write_export

    doc = export_run(args.run_dir, h5=args.h5, n_synthetic=args.n_synthetic,
                     synthetic_length=args.synthetic_length, n_h5_paths=args.n_h5_paths, seed=args.seed)
    write_export(doc, out)
    m = doc["model"]
    n_ref = len(doc["reference"]["sequences"])
    print(f"wrote {out}: GRU {m['input_size']}->{m['hidden_size']}, {len(doc['features'])} features, "
          f"{n_ref} reference sequences ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
