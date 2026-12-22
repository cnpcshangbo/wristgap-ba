"""Shared command-line options, a process pool and CSV files."""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def parser(doc, solves=False, out=None):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if solves:
        p.add_argument("--data-root", help="root of the datasets (default: $WRISTGAP_DATA or ./data)")
        p.add_argument("--cache", help="cache folder (default: $WRISTGAP_CACHE or <data root>/cache)")
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes (default: %(default)s)")
        p.add_argument("--limit", type=int, help="run only the first N tasks, as a quick check")
    if out:
        p.add_argument("--out", type=Path, default=Path(out), help="output (default: %(default)s)")
    return p


def setup(args):
    from . import paths
    if args.data_root or args.cache:
        root = args.data_root or os.environ.get("WRISTGAP_DATA", "data")
        paths.set_data_root(root, args.cache or os.environ.get("WRISTGAP_CACHE"))
    if not paths.DATA.is_dir():
        sys.exit(f"data root {paths.DATA} not found: use --data-root or WRISTGAP_DATA (see README.md)")


def _start(data, cache):
    from . import paths
    paths.set_data_root(data, cache)


def _guard(f, t):
    try:
        return t, f(t), None
    except Exception:
        return t, None, traceback.format_exc()


def pool(f, tasks, workers, name=str):
    """Yield (task, result) as tasks finish. A failed task is reported and makes the program exit with an error at the end."""
    from . import paths
    t0, failed = time.time(), 0
    # Workers are spawned, not forked: OpenCV can deadlock in a forked child.
    with ProcessPoolExecutor(min(workers, max(1, len(tasks))), mp_context=mp.get_context("spawn"), initializer=_start, initargs=(paths.DATA, paths.CACHE)) as ex:
        for i, fu in enumerate(as_completed([ex.submit(_guard, f, t) for t in tasks]), 1):
            t, r, error = fu.result()
            print(f"[{i}/{len(tasks)}] {name(t)} {'FAILED' if error else 'done'} ({time.time() - t0:.0f} s)", flush=True)
            if error:
                failed += 1
                print(error, file=sys.stderr, flush=True)
            else:
                yield t, r
    if failed:
        sys.exit(f"{failed} of {len(tasks)} tasks failed")


def write_csv(path, rows, digits=9):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    f = lambda v: "" if v is None else f"{v:.{digits}g}" if isinstance(v, float) else v
    with path.open("w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(fields)
        w.writerows([[f(r.get(k)) for k in fields] for r in rows])
    print(f"wrote {path} ({len(rows)} rows)")


def read_csv(path, numeric=()):
    """Columns in `numeric` become floats, with NaN for empty cells."""
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in numeric:
            r[k] = float(r[k]) if r[k] != "" else float("nan")
    return rows
