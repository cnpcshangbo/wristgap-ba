"""Compare regenerated tables and text numbers with those printed in the manuscript (tests/manuscript/). Exits with an error on any difference."""
import json
import sys
from pathlib import Path

import _path  # noqa: F401
from wristgap_ba import cli, paths


def main():
    p = cli.parser(__doc__)
    p.add_argument("--tables", type=Path, default=Path("tables"), help="output of make_tables.py (default: %(default)s)")
    a = p.parse_args()
    ref, bad = paths.REPO / "tests/manuscript", 0
    for i in range(1, 6):
        new, old = ((d / f"table{i}.tex").read_text().splitlines() for d in (a.tables, ref))
        diff = [(x, y) for x, y in zip(old, new) if x != y]
        bad += len(diff) + abs(len(new) - len(old))
        print(f"Table {i}: {len(old) - len(diff)} of {len(old)} rows identical")
        for x, y in diff:
            print("  manuscript :", x, "\n  regenerated:", y)
    new, old = (json.loads((d / "text_numbers.json").read_text()) for d in (a.tables, ref))
    diff = [k for k in old if new.get(k) != old[k]]
    bad += len(diff)
    print(f"Text: {len(old) - len(diff)} of {len(old)} entries identical")
    for k in diff:
        print(f"  {k}\n  manuscript : {old[k]}\n  regenerated: {new.get(k)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
