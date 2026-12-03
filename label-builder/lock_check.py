#!/usr/bin/env python3
"""Check whether a directory's filesystem supports the file locking HDF5 needs.

Usage: python lock_check.py DIR [DIR ...]

For each directory, creates (and removes) a temporary file and tests:
  - flock():          what HDF5 uses by default
  - h5py.File(..,'w'): exactly what the label builder does
Exit status is 0 if every directory passes the HDF5 test, 1 otherwise.
If a directory fails, either write elsewhere or set HDF5_USE_FILE_LOCKING=FALSE.
"""
import argparse
import fcntl
import os
import subprocess
import sys
import tempfile


def fs_type(path):
    try:
        out = subprocess.run(["stat", "-f", "-c", "%T", path],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def check_flock(d):
    fd, p = tempfile.mkstemp(prefix=".lock_check_", dir=d)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True, "ok"
    except OSError as e:
        return False, str(e)
    finally:
        os.close(fd)
        os.remove(p)


def check_h5py(d):
    try:
        import h5py
    except ImportError:
        return None, "h5py not installed"
    if os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE":
        print("  note: HDF5_USE_FILE_LOCKING=FALSE is set; h5py test will not exercise locking")
    fd, p = tempfile.mkstemp(prefix=".lock_check_", suffix=".h5", dir=d)
    os.close(fd)
    os.remove(p)  # let HDF5 create it itself, as the label builder does
    try:
        h5py.File(p, "w").close()
        return True, "ok"
    except OSError as e:
        return False, str(e)
    finally:
        if os.path.exists(p):
            os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", metavar="DIR", help="directory to test")
    args = ap.parse_args()

    all_ok = True
    for d in args.dirs:
        d = os.path.abspath(d)
        print(f"{d}  [fs type: {fs_type(d)}]")
        if not os.path.isdir(d) or not os.access(d, os.W_OK):
            print("  ERROR: not a writable directory")
            all_ok = False
            continue
        for name, fn in (("flock", check_flock), ("h5py ", check_h5py)):
            ok, msg = fn(d)
            status = "PASS" if ok else ("SKIP" if ok is None else "FAIL")
            print(f"  {name}: {status}" + ("" if ok else f"  ({msg})"))
            if name.startswith("h5py") and ok is False:
                all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
