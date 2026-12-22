"""Front-end study (Section 5): mean error of every gap for every front end. Output for Table 2 and Fig. 2.

front ends: D baseline, M mask, T cross-hand calibration, E exposure timestamps, C sharper video, and combinations;
            every one is solved without and with cube anchors
units:      H holdout (5 s), V_* development folds (5 s), G1 new gaps (1 s), G2 gaps of 2.5 s inside the holdout
settings:   main (gamma 1.5, limits 500 to 25000), open (gamma 1, limits practically inactive)
"""
import _path  # noqa: F401
from wristgap_ba import cli


def tags(t):
    from wristgap_ba import umi_frontend
    umi_frontend.scan_tags(*t)


def job(t):
    from wristgap_ba import umi_pipeline as up
    unit, front_end, settings = t
    return [r for s in settings for r in up.evaluate(unit, front_end, s)]


def main():
    from wristgap_ba import umi_pipeline as up
    p = cli.parser(__doc__, solves=True, out="runs/frontend_errors.csv")
    p.add_argument("--units", nargs="+", default=list(up.UNITS), choices=list(up.UNITS))
    p.add_argument("--front-ends", nargs="+", default=list(up.FRONT_ENDS), choices=list(up.FRONT_ENDS))
    p.add_argument("--settings", nargs="+", default=["main", "open"], choices=list(up.SOLVERS))
    a = p.parse_args()
    cli.setup(a)
    list(cli.pool(tags, [(ep, g) for ep in sorted({e for u in a.units for e, *_ in up.UNITS[u]}) for g in "AB"], a.workers))
    tasks = [(u, f, a.settings) for u in a.units for f in a.front_ends][:a.limit]
    rows = [r for _, rs in cli.pool(job, tasks, a.workers, lambda t: f"{t[0]} {t[1]}") for r in rs]
    cli.write_csv(a.out, sorted(rows, key=lambda r: (r["unit"], r["front_end"], r["setting"], r["ep"], r["hand"], r["a"], r["cube"])))


if __name__ == "__main__":
    main()
