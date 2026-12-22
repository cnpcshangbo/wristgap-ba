"""Repeated weight updates (Fig. 4): exact redundancy, observation counts, and counts with the first weight held."""
import numpy as np

from . import datasets as D

KEEP = ("sse_a", "n_acc", "n_visrow", "r_acc_ex", "r_vis_ex", "w_vce")
RATIO_RANGE = (0.0024, 0.046)       # inertial redundancy over number of inertial components
N = 12


def _record(err, d):
    return dict(err=err, w_used=[float(x) for x in d["w_used"]], **{k: [None if v is None else float(v[k]) for v in d["traj"]] for k in KEEP})


def run(key, K=None):
    wi = D.thin(key, D.window_inputs(key), K)
    out = dict(key=[*key, K], runs={})
    out["runs"]["exact"] = _record(*D.solve(wi, mode="vce", n_estimates=N))
    out["runs"]["count"] = _record(*D.solve(wi, mode="count", n_estimates=N))
    w1 = out["runs"]["count"]["w_vce"][0]
    out["runs"]["count_held"] = _record(*D.solve(wi, mode="fixed", w_fixed=w1, n_estimates=N, hold_first=True))
    return out


def summary(rows):
    """Median share of the logarithmic drop in the inertial residual at the third update that remains when the weight is held."""
    drop = lambda r, m: np.log(np.array([np.nan if v is None else v for v in r["runs"][m]["sse_a"]], float))
    d = {m: np.array([drop(r, m)[2] - drop(r, m)[0] for r in rows]) for m in ("count", "count_held")}
    return float(np.nanmedian(d["count_held"]) / np.nanmedian(d["count"]))
