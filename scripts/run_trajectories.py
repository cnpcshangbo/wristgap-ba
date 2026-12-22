"""Compute the paths of the two holdout windows of Fig. 3 from the raw data: the largest baseline error, and the middle of the ranking by full front-end error.

The output contains reference positions of the primary-rig dataset, whose terms apply. Draw the figure with scripts/make_figures.py."""
import json

import _path  # noqa: F401
from wristgap_ba import cli


def job(front_end):
    from wristgap_ba import umi_pipeline as up
    E, kw, out = up.build("H", front_end), up.SOLVERS["main"], {}
    for ep in E:
        P = {g: up.first_pass(E, ep, g, kw) for g in "AB"}
        for g in "AB":
            for w in E[ep]["wins"]:
                wi = up.window(E, ep, g, w)
                p, r = P[g][1][w]["p"], P[g][1][w]
                if front_end == "MT":
                    wi["cc"] = up.cube_anchors(wi, P[up.other[g]][0])
                    if wi["cc"]:
                        p, _, r = up.solve(wi, **kw)
                out[ep, g, w] = (p, r["err"], wi["p_ref"])
    return out


def main():
    p = cli.parser(__doc__, solves=True, out="runs/trajectories.json")
    a = p.parse_args()
    cli.setup(a)
    R = dict(cli.pool(job, ["D", "MT"], min(a.workers, 2)))
    B, F = R["D"], R["MT"]
    first = max(B, key=lambda k: B[k][1])
    order = sorted(F, key=lambda k: F[k][1])
    second = order[len(order) // 2 - 1]
    second = order[len(order) // 2] if second == first else second
    rows = [dict(key=[k[0], k[1], *k[2]], baseline_mm=B[k][1], full_mm=F[k][1], reference=F[k][2][k[2][0] - 30:k[2][1] + 30].tolist(),
                 baseline=B[k][0].tolist(), full=F[k][0].tolist()) for k in (first, second)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(rows=rows)))
    print(f"wrote {a.out}:", [(r["key"], round(r["baseline_mm"], 2), round(r["full_mm"], 2)) for r in rows])


if __name__ == "__main__":
    main()
