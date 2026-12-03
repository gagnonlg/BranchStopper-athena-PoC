#!/usr/bin/env python3
"""Build branch-stopper training labels and features from athena branch dumps.

  python build_labels.py branch_dump.root -o branch_labels.h5
  python build_labels.py dump.root --ambi ambi_dump.root -o out.h5     # OUTSIDE_TF runs
  python build_labels.py dump.root --check-only                        # checks + summary, no output

Prints a JSON summary on stdout. Exit status: 0 on success, 1 if consistency checks fail
(unless --no-strict), 2 on unusable input. Output is written only on success.
"""

import argparse
import json
import sys

from branchlabels.build import CheckError, build_file
from branchlabels.labels import FatalDumpError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="branch dump ROOT file (TrackFindingAlg.branchDumpFile)")
    ap.add_argument("-o", "--output", help="output HDF5 file")
    ap.add_argument("--ambi", help="ambiguity dump (AmbiguityResolutionAlg.ambiDumpFile), OUTSIDE_TF only")
    ap.add_argument("--no-strict", action="store_true", help="report check failures but still write output")
    ap.add_argument("--check-only", action="store_true", help="run checks and print the summary only")
    ap.add_argument("--events-per-chunk", type=int, default=10, help="events processed at once (memory)")
    args = ap.parse_args(argv)
    if bool(args.output) == args.check_only:
        ap.error("give exactly one of -o OUTPUT or --check-only")

    try:
        result = build_file(args.dump, None if args.check_only else args.output, args.ambi,
                            strict=not args.no_strict, events_per_chunk=args.events_per_chunk,
                            log=lambda m: print(m, file=sys.stderr))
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
