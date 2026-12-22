"""Regenerate Tables 1 to 5 as LaTeX rows, and the numbers quoted in the text, from the files in results/."""
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from wristgap_ba import analysis as A, cli, feedback, gate, paths, umi_pipeline as up, weighting as W
from wristgap_ba.datasets import PLATFORMS

num = lambda x, d=2: f"${x:+.{d}f}$"
ci = lambda c, d=2: f"[{num(c[0], d)}, {num(c[1], d)}]"
both = lambda r: f"{num(r['diff'])} {ci(r['ci'])}"
plain = lambda r: f"{r['v']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
row = lambda *c: " & ".join(c) + r"\\"


def table1(res):
    n = lambda d: str(2 * sum(map(len, d.values())))
    b = lambda d: str(sum(map(len, d.values())))
    return [row("Development", "5.0", n(up.FOLDS), str(len(A.BLOCKS)), "used to select components"),
            row("Holdout", "5.0", n(up.HOLDOUT), b(up.HOLDOUT), "scored repeatedly before this study"),
            row("Holdout, shorter gaps", "2.5", n(up.SHORT_2S5), b(up.SHORT_2S5), "inside the holdout intervals"),
            row("New short gaps", "1.0", n(up.SHORT_1S), b(up.SHORT_1S), "in-gap frames not scored before")] + earlier_session_row(res)


def earlier_session_row(res):
    R = cli.read_csv(res / "fault_cases_earlier_session.csv")
    return [row(r"Earlier session (\texttt{ep0})", "5.0", str(len(R)), str(len({r["window"].split("|")[3] for r in R})), "calibration-failure case")]


def table2(res):
    T, sets = A.frontends(res / "frontend_errors.csv"), ("holdout", "pooled", "new_1s")
    mean = lambda v, s: f"{np.mean([T[v][k] for k in A.select(T, s)]):.2f}"
    cmp = {(n, s): A.compare_frontends(T, s, a, b) for n, a, b in A.LADDER for s in sets}
    cell = lambda n, s: both(cmp[n, s]) + ("$^{*}$" if cmp[n, s]["supported"] or cmp[n, s]["harmful"] else "")
    out = ["Baseline (fixed crop) & " + " & & ".join(mean(A.BASE, s) for s in sets) + r" &\\"]
    for name, n, v in (("+ finger-tag mask", "mask", A.MASK), ("+ cross-hand calibration", "t_gc", A.MASK_TGC), ("+ cube anchors (full)", "cube", A.FULL)):
        out.append(row(name, *[f"{mean(v, s)} & {cell(n, s)}" for s in sets]))
    return out + ["Full against baseline & & " + " & & ".join(cell("full", s) for s in sets) + r"\\"]


def table3(res):
    mode = ["offline, both end poses known", "offline, both end poses known", "both end poses known", "offline, images only", "online", "online"]
    return [row(r["system"], r["mean"], r["coverage"] + r"\%", m) for r, m in zip(json.loads((res / "published_systems.json").read_text())["rows"], mode)]


def table4(res):
    S = A.Weighting(res / "weighting_errors.csv")
    five = lambda p: len(S.keys(p, "5s"))
    out = [row("Windows (5 s windows) / clusters", *[f"{len(S.keys(p))} ({five(p)}) / {S.versus(p, W.COUNT)['n_clusters']}" for p in PLATFORMS]),
           row("Adaptive weighting, mean error", *[f"{S.errors(p, W.VCE).mean():.2f}" for p in PLATFORMS])]
    names = ["Constant, tuned", "Constant, worst transfer", "Cauchy kernel, tuned", "DCS kernel, tuned", "Barron kernel, tuned", "Count as redundancy",
             "Covariance tuning, as published", "Covariance tuning, scale tuned"]
    return out + [row(n, *[both(f(S, p)) for p in PLATFORMS]) for n, (_, f) in zip(names, A.WEIGHTING_ROWS)]


def table5(G):
    share = lambda g: f"{100 * g['degraded_without_fault']:.0f}\\%"
    return [row("Windows / cases", *[f"{G[p]['windows']} / {G[p]['cases']}" for p in PLATFORMS]),
            row("AUC, primary indicator", *[plain(G[p]["auc"]) for p in PLATFORMS]),
            row(r"\quad without the stored calibration (post hoc)", plain(G["umi"]["no_reference"]["auc"]), *["not used"] * 3),
            row("AUC, Fisher baseline", *[plain(G[p]["fisher"]) for p in PLATFORMS]),
            row("Recall / false-alarm rate", *[f"{G[p]['recall']['v']:.2f} / {G[p]['false_alarms']['v']:.2f}" for p in PLATFORMS]),
            row("Degraded without fault", *[share(G[p]) for p in PLATFORMS]),
            row("All three criteria met", *["yes" if G[p]["criteria_met"] else "no" for p in PLATFORMS])]


def text_numbers(res, R, G):
    """Numbers quoted in Sections 5 to 7, as {description: string}"""
    T, T_open = A.frontends(res / "frontend_errors.csv"), A.frontends(res / "frontend_errors.csv", "open")
    S = A.Weighting(res / "weighting_errors.csv")
    r3 = lambda r, d=2: f"{r['diff']:+.{d}f} [{r['ci'][0]:+.{d}f}, {r['ci'][1]:+.{d}f}]"
    neg = lambda r, d=2: f"{-r['diff']:+.{d}f} [{-r['ci'][1]:+.{d}f}, {-r['ci'][0]:+.{d}f}]"
    F = lambda s, a, b, t=T: A.compare_frontends(t, s, a, b)
    o = {}
    removed = {n: (a, b) for n, a, b in A.REMOVED}
    o["5.1 mask removed from the full front end, holdout: cost"] = neg(F("holdout", *removed["mask"]))
    for s in ("holdout", "development", "pooled"):
        o[f"5.1 mask supported when added alone and when removed: {s}"] = " ".join(str(F(s, *x)["supported"]) for x in ((A.MASK, A.BASE), removed["mask"]))
    o["5.1 cross-hand calibration, 2.5 s gaps"] = r3(F("holdout_2.5s", A.MASK_TGC, A.MASK))
    o["5.1 cube anchors added alone, pooled"] = r3(F("pooled", ("D", 1), A.BASE))
    o["5.1 cross-hand calibration, open setting, pooled"] = r3(F("pooled", A.MASK_TGC, A.MASK, T_open))
    o["5.1 cube anchors, open setting, pooled"] = r3(F("pooled", A.FULL, A.MASK_TGC, T_open))
    o["5.2 sign-flip p: mask added / removed / full, holdout; mask added, pooled"] = " / ".join(
        f"{F(s, a, b)['p_sign_flip']:.3f}" for s, a, b in (("holdout", A.MASK, A.BASE), ("holdout", *removed["mask"]), ("holdout", A.FULL, A.BASE), ("pooled", A.MASK, A.BASE)))
    c = F("new_1s", *removed["mask"])["ci_time"]
    o["5.3 mask inside the full front end, 1 s gaps, time-block interval"] = f"[{c[0]:+.2f}, {c[1]:+.2f}]"
    for n, a, b in A.DROPPED:
        o[f"5.4 {n} added to the full front end, pooled"] = r3(F("pooled", a, b))
    o["5.4 full front end, average of four streams"] = f"{A.stream_mean(T, A.FULL):.2f}"
    o["5.5 holdout windows below 20 mm: full, baseline"] = ", ".join(str(sum(T[v][k] < 20 for k in A.select(T, "holdout"))) for v in (A.FULL, A.BASE))
    k = A.example_windows(T)[1]
    o["5.5 second window of Fig. 3: full minus baseline"] = f"{T[A.FULL][k] - T[A.BASE][k]:+.1f}"
    o["6.1 best constant in hindsight, largest gain"] = f"{max(S.oracle(p)['diff'] for p in PLATFORMS):.2f}"
    for p in ("trumi", "euroc", "tumvi"):
        o[f"6.1 against the tuned constant, 5 s, {p}"] = r3(S.versus(p, W.tuned(S.C, p), "5s"))
    x = W.transferred(S.C, "trumi", "umi")
    o["6.2 TRUMI constant on the primary rig: cost"] = neg(S.versus("umi", x))
    o["6.2 the same, 12 holdout windows"] = neg(S.versus("umi", x, "holdout"))
    o["6.2 the same, median cost on the holdout"] = f"{-S.versus('umi', x, 'holdout')['median']:.1f}"
    o["6.2 TRUMI constant rescaled by nominal noise: cost"] = neg(S.versus("umi", W.transferred(S.C, "trumi", "umi", True)), 1)
    o["6.3 covariance tuning, mean error on the primary rig"] = f"{S.errors('umi', 'li_once').mean():.2f}"
    o["6.3 its start weight alone, primary rig"] = f"{S.errors('umi', 'li_start').mean():.2f}"
    o["6.3 updated at every stage, primary rig"] = f"{S.errors('umi', 'li_staged').mean():.2f}"
    o["6.3 updated at every stage, largest difference elsewhere"] = f"{max(abs(S.versus(p, 'li_staged')['diff']) for p in PLATFORMS[1:]):.2f}"
    o["6.3 covariance tuning minus tuned constant, EuRoC"] = r3(S.compare("euroc", "li_once", W.tuned(S.C, "euroc")))
    o["6.3 nominal over tuned weight, primary rig"] = f"{W.nominal_weight('umi') / S.C['weight']['umi']:.0f}"
    o["6.3 selected scale factors"] = ", ".join(f"{S.C['li_scale'][p]:.2g}" for p in PLATFORMS)
    L = [v["diff"] for v in A.landmark_limit(res / "landmark_limit_errors.csv").values()]
    o["6.4 counts minus exact, at most 40 or fewer landmarks, primary rig: range"] = f"{min(L):.1f} to {max(L):.1f}"
    share = {p: feedback.summary(v) for p, v in A.feedback_rows(res / "weight_feedback.json").items() if p in PLATFORMS}
    o["6.4 share of the drop left with the weight held is below one half on"] = ", ".join(p for p in PLATFORMS if share[p] < 0.5)
    V = gate.curves(R)
    d = lambda *k: V[k]["diff"]
    o["7.1 primary rig, 5 s: 25, 100, 200 mm, 5 deg"] = ", ".join(f"{d('umi', 5.0, *k):.1f}" for k in (("t", 25.0), ("t", 100.0), ("t", 200.0), ("R", 5.0)))
    c = V["umi", 5.0, "t", 100.0]["ci"]
    o["7.1 interval for 100 mm"] = f"[{c[0]:.1f}, {c[1]:.1f}]"
    o["7.1 primary rig, 5 s, time offsets: largest change below 1 mm"] = str(max(abs(v["diff"]) for k, v in V.items() if k[:3] == ("umi", 5.0, "dt")) < 1)
    o["7.1 largest effect on TUM-VI"] = f"{max(v['diff'] for k, v in V.items() if k[0] == 'tumvi'):.1f} at {max((k for k in V if k[0] == 'tumvi'), key=lambda k: V[k]['diff'])[1:]}"
    o["7.2 recall without the stored calibration"] = f"{G['umi']['no_reference']['recall']['v']:.2f}"
    E = gate.load(res / "fault_cases_earlier_session.csv")
    tau = gate.thresholds()["umi"]
    o["7.2 earlier session: mean error, degraded, rejected"] = f"{np.mean([r['err_mm'] for r in E]):.1f}, {sum(r['bad'] for r in E)}, {sum(gate.score(r, 'combined', tau) > tau['tau']['combined'] for r in E)}"
    o["7.2 earlier session: distance of t_gc from the stored value"] = ", ".join(f"{x:.0f}" for x in sorted({round(r["tgc_prior_mm"], 3) for r in E}))
    return o


def main():
    p = cli.parser(__doc__, out="tables")
    p.add_argument("--results", type=Path, default=paths.RESULTS, help="folder with the per-gap results (default: results/)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, G = A.calibration_check(a.results / "fault_cases_eval.csv")
    for i, rows in enumerate((table1(a.results), table2(a.results), table3(a.results), table4(a.results), table5(G)), 1):
        (a.out / f"table{i}.tex").write_text("\n".join(rows) + "\n")
    text = text_numbers(a.results, R, G)
    (a.out / "text_numbers.json").write_text(json.dumps(text, indent=1) + "\n")
    print("\n".join(f"{k}: {v}" for k, v in text.items()))
    print(f"wrote {a.out}/table1.tex to table5.tex and text_numbers.json")


if __name__ == "__main__":
    main()
