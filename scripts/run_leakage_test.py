"""Leakage test (Section 3.4): replace the reference poses inside the gaps by random numbers, rebuild the front end and compare the solutions."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import _path  # noqa: F401
from wristgap_ba import cli


def job(randomize):
    from wristgap_ba import umi_pipeline as up
    up.UNITS["G1"] = up.UNITS["G1"][:1]         # episode ep1
    rng = np.random.default_rng(20261222)

    def load(ep):
        n, t, r = up.raw(ep)
        for g in "AB":
            for a, b in up.SHORT_1S[ep] if randomize else []:
                r[g]["p_ref"][a:b] = rng.normal(size=(b - a, 3))
                r[g]["R_ref"][a:b] = Rot.random(b - a, random_state=1).as_matrix()
        return n, t, r

    E = up.build_uncached("G1", "MT", load)
    P = {g: up.first_pass(E, "ep1", g, up.SOLVERS["main"]) for g in "AB"}
    out = []
    for g in "AB":
        for w in E["ep1"]["wins"]:
            wi = up.window(E, "ep1", g, w)
            wi["cc"] = up.cube_anchors(wi, P[up.other[g]][0])
            out.append(up.solve(wi, **up.SOLVERS["main"])[0])
    return np.array(out)


def main():
    a = cli.parser(__doc__, solves=True).parse_args()
    cli.setup(a)
    R = dict(cli.pool(job, [False, True], 2, lambda t: "random poses in the gaps" if t else "original data"))
    d = float(np.abs(R[False] - R[True]).max())
    print(f"largest change of any output position: {d} m")
    if d:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
