"""Fault study (Section 7): error and indicators for 34 calibration states per gap. Output for Table 5 and Fig. 5.

--split sel also computes the thresholds and the primary indicator of every dataset and writes them as JSON.
"""
import json

import _path  # noqa: F401
from wristgap_ba import cli


def job(t):
    from wristgap_ba import faults
    return faults.run_window(t)


def main():
    p = cli.parser(__doc__, solves=True, out="runs")
    p.add_argument("--platforms", nargs="+", default=["umi", "trumi", "euroc", "tumvi"], choices=["umi", "trumi", "euroc", "tumvi"])
    p.add_argument("--split", choices=["sel", "eval"], default="eval")
    a = p.parse_args()
    cli.setup(a)
    from wristgap_ba import faults, gate
    tasks = [t for q in a.platforms for t in faults.tasks(q, a.split)][:a.limit]
    rows = [r for _, rs in cli.pool(job, tasks, a.workers) for r in rs]
    cli.write_csv(a.out / f"fault_cases_{a.split}.csv", rows)
    if a.split == "sel":
        T = gate.freeze(gate.load(a.out / "fault_cases_sel.csv"))
        (a.out / "thresholds.json").write_text(json.dumps(T, indent=1))
        print({q: (v["primary"], v["tau"][v["primary"]]) for q, v in T.items()})


if __name__ == "__main__":
    main()
