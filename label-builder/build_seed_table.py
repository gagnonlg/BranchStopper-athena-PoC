#!/usr/bin/env python3
"""Build a per-seed table (features + labels) for a seed-filter model from athena branch dumps.

  python build_seed_table.py branch_dump.root -o seeds.h5
  python build_seed_table.py dump.root --ambi ambi_dump.root -o seeds.h5   # OUTSIDE_TF runs
  python build_seed_table.py dump.root --no-context -o seeds.h5            # dumps with seed fraction < 1
  python build_seed_table.py dump.root --check-only

Definitions: branchlabels/seeds.py. The same consistency checks as build_labels.py run on every
event block. Prints a JSON summary on stdout. Exit status: 0 OK, 1 checks failed (unless --no-strict),
2 unusable input. Output is written only on success.
"""

import argparse
import json
import os
import sys

import numpy as np

from branchlabels import seeds as seeds_mod
from branchlabels.build import CheckError, H5Writer
from branchlabels.checks import run_checks
from branchlabels.labels import FatalDumpError, build_structure
from branchlabels.reader import iter_dump

SEED_TABLE_VERSION = 1


class SeedH5Writer(H5Writer):
    """Layout: features [N, F] float32, feature_names, categorical_features, keys/<col>, labels/<col>;
    attrs seed_table_version, source, meta, label_doc (= seeds.py docstring), summary."""

    def append_table(self, dump, feats, keys, labels) -> None:
        X = feats.to_numpy(dtype=np.float32)
        if not np.isfinite(X).all():
            bad = [c for c in feats.columns if not np.isfinite(feats[c].to_numpy(np.float32)).all()]
            raise FatalDumpError(f"non-finite features: {bad}")
        if "feature_names" not in self.h:
            self.h.attrs["seed_table_version"] = SEED_TABLE_VERSION
            self.h.attrs["source"] = dump.source
            self.h.attrs["meta"] = json.dumps(dump.meta)
            self.h.attrs["label_doc"] = seeds_mod.__doc__ or ""
            self.h.create_dataset("feature_names", data=np.array(feats.columns, dtype="S"))
            self.h.create_dataset("categorical_features",
                                  data=np.array([c for c in seeds_mod.CATEGORICAL if c in feats.columns], dtype="S"))
            self.names = list(feats.columns)
        elif list(feats.columns) != self.names:
            raise FatalDumpError("feature columns changed between event blocks")
        if len(X) == 0:
            return
        self._append("features", X)
        for c in keys.columns:
            self._append(f"keys/{c}", keys[c].to_numpy())
        for c in labels.columns:
            self._append(f"labels/{c}", labels[c].to_numpy())
        self.n += len(X)


def build_seed_file(dump_path, output, ambi_path=None, strict=True, context=True, events_per_chunk=10, log=None):
    summ = seeds_mod.SeedSummary()
    problems = []
    tmp = f"{output}.tmp" if output else None
    writer = SeedH5Writer(tmp) if output else None
    try:
        for i, chunk in enumerate(iter_dump(dump_path, ambi_path, events_per_chunk)):
            p = run_checks(chunk, build_structure(chunk))
            if p and strict:
                raise CheckError(p)
            problems += p
            feats, keys, labels = seeds_mod.build_seed_table(chunk, context=context)
            summ.add(chunk, labels, keys)
            if writer:
                writer.append_table(chunk, feats, keys, labels)
            if log:
                log(f"block {i}: {int(summ.c['events'])} events, {int(summ.c['seeds'])} seeds")
        result = summ.to_dict()
        if problems:
            result["problems"] = problems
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="branch dump ROOT file (TrackFindingAlg.branchDumpFile)")
    ap.add_argument("-o", "--output", help="output HDF5 file")
    ap.add_argument("--ambi", help="ambiguity dump (AmbiguityResolutionAlg.ambiDumpFile), OUTSIDE_TF only")
    ap.add_argument("--no-context", action="store_true", help="skip seed-sharing features (needed if seed fraction < 1)")
    ap.add_argument("--no-strict", action="store_true", help="report check failures but still write output")
    ap.add_argument("--check-only", action="store_true", help="run checks and print the summary only")
    ap.add_argument("--events-per-chunk", type=int, default=10, help="events processed at once (memory)")
    args = ap.parse_args(argv)
    if bool(args.output) == args.check_only:
        ap.error("give exactly one of -o OUTPUT or --check-only")
    try:
        result = build_seed_file(args.dump, None if args.check_only else args.output, args.ambi,
                                 strict=not args.no_strict, context=not args.no_context,
                                 events_per_chunk=args.events_per_chunk, log=lambda m: print(m, file=sys.stderr))
    except CheckError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    except (FatalDumpError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for prob in result.get("problems", []):
        print(f"WARNING (--no-strict): {prob}", file=sys.stderr)
    print(json.dumps(result, indent=2))
    if args.output:
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
