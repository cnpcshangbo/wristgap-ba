"""Weighting study (Section 6). Output for Table 4 and the text on transferred constants and scarce landmarks.

--split eval        all methods of Table 4 on the evaluation split, with the constants in config/constants.json
--split sel         grid search on the selection split; writes the chosen constants as JSON
--landmarks 40 ...  evaluation with at most this many visible landmarks per frame (adaptive weighting and counts only)
"""
import json

import numpy as np

import _path  # noqa: F401
from wristgap_ba import cli


def source(t):
    from wristgap_ba import datasets as D, umi_pipeline as up
    return up.build(t[1], "MTEC") and None if t[0] == "umi" else D.prepare(*t)


def evaluate(t):
    from wristgap_ba import datasets as D, weighting as W
    key, K, methods, li_scale = t
    wi = D.window_inputs(key)
    base = dict(platform=key[0], window=key[1], gap_s=key[2], placement=key[3], index=key[4], tilt_deg=key[5], cluster=wi["cluster"])
    wi = D.thin(key, wi, K)
    if K is None:
        return [dict(base, method=m, err_mm=e, w_final=w) for m, (e, w) in W.run(key, wi, methods, li_scale).items()]
    rows = []
    for m in ("vce", "count"):
        e, d = D.solve(wi, mode=m)
        if m == "vce" and (d["v3"] is None or d["v4"] is None):
            return []           # fewer than 10 landmarks: no redundancy, window dropped for both methods
        rows.append(dict(base, max_landmarks=K, method=f"{m}_1", err_mm=e, w_final=float(d["w_final"])))
    return rows


def select_weight(key):
    from wristgap_ba import datasets as D, weighting as W
    wi, prefix = D.window_inputs(key), {}
    first = W.li_first_solve(key, wi)
    err = [D.solve(wi, mode="fixed", w_fixed=w, prefix=prefix)[0] for w in W.W_GRID]
    li = [D.solve(wi, mode="fixed", w_fixed=float(np.clip(s * first["w"], 1, 1e7)), prefix=prefix)[0] for s in W.LI_GRID]
    return err, li


def select_kernel(t):
    from wristgap_ba import datasets as D, weighting as W
    key, w = t
    wi, prefix = D.window_inputs(key), {}
    return [[D.solve(wi, mode="fixed", w_fixed=w, kernel=k, kernel_scale=s * m, prefix=prefix)[0] for m in W.KERNEL_GRID] for k, s in W.KERNELS.items()]


def main():
    p = cli.parser(__doc__, solves=True, out="runs")
    p.add_argument("--platforms", nargs="+", default=["umi", "trumi", "euroc", "tumvi"], choices=["umi", "trumi", "euroc", "tumvi"])
    p.add_argument("--split", choices=["sel", "eval"], default="eval")
    p.add_argument("--landmarks", nargs="+", type=int, help="limits on the visible landmarks per frame, for example 4 6 8 12 20 40")
    p.add_argument("--constants", help="JSON with tuned constants (default: config/constants.json)")
    a = p.parse_args()
    cli.setup(a)
    from pathlib import Path
    from wristgap_ba import datasets as D, weighting as W
    C = W.constants(Path(a.constants) if a.constants else None)
    src = [("umi", u) for u in (["H", "V_fold1_core"] if a.split == "eval" else ["V_fold1_core", "V_fold2_hi", "V_fold3_alt"])] if "umi" in a.platforms else []
    src += [(q, *s) for q in a.platforms if q != "umi" for s in D.sources(q, a.split)]
    if a.limit is None:
        list(cli.pool(source, src, min(a.workers, 6)))      # front ends first; each needs about 3 GB of memory
    keys = {q: D.windows(q, a.split)[:a.limit] for q in a.platforms}
    if a.split == "sel":
        out = {}
        for q in a.platforms:
            r = [x for _, x in cli.pool(select_weight, keys[q], a.workers)]
            w = W.W_GRID[int(np.argmin(np.mean([x[0] for x in r], 0)))]
            s = W.LI_GRID[int(np.argmin(np.mean([x[1] for x in r], 0)))]
            k = np.mean([x for _, x in cli.pool(select_kernel, [(k, w) for k in keys[q]], a.workers)], 0)
            out[q] = dict(weight=w, li_scale=s, kernel_scale={n: W.KERNELS[n] * W.KERNEL_GRID[int(np.argmin(k[i]))] for i, n in enumerate(W.KERNELS)})
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "constants.json").write_text(json.dumps({n: {q: v[n] for q, v in out.items()} for n in ("weight", "kernel_scale", "li_scale")}, indent=1))
        print(json.dumps(out, indent=1))
        return
    if a.landmarks:
        tasks = [(k, K, None, None) for q in a.platforms for K in a.landmarks for k in keys[q] if k[2] >= 1.0]
    else:
        tasks = [(k, None, W.evaluation_methods(C, q), C["li_scale"][q]) for q in a.platforms for k in keys[q]]
    rows = [r for _, rs in cli.pool(evaluate, tasks, a.workers, lambda t: f"{t[0]} {t[1] or ''}") for r in rs]
    cli.write_csv(a.out / ("landmark_limit_errors.csv" if a.landmarks else "weighting_errors.csv"), rows)


if __name__ == "__main__":
    main()
