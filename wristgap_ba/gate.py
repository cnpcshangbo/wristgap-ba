"""Calibration check (Section 7.2): labels, thresholds from the selection split, scores on held-out cases."""
import collections
import json

import numpy as np

from . import paths, stats
from .cli import read_csv
from .umi_pipeline import HOLDOUT

COMMON = ["vis_rms", "vis_med", "g_dev", "innov_rot", "innov_acc"]
PLATFORMS = ["umi", "trumi", "euroc", "tumvi"]


def members(platform):
    return COMMON[:3] + ["tgc_prior_mm"] + COMMON[3:] if platform == "umi" else COMMON


def thresholds(path=None):
    return json.loads((path or paths.CONFIG / "thresholds.json").read_text())


def load(path):
    """Cases with their label. Degraded: error above 20 mm on the primary rig, above twice the healthy median for the same gap length elsewhere."""
    R = read_csv(path, COMMON + ["lmin", "tgc_prior_mm", "gap_s", "size", "err_mm", "w_final"])
    healthy = collections.defaultdict(list)
    for r in R:
        if r["fault"] == "none" and np.isfinite(r["err_mm"]):
            healthy[r["platform"], r["gap_s"]].append(r["err_mm"])
    for r in R:
        limit = 20.0 if r["platform"] == "umi" else 2 * np.median(healthy[r["platform"], r["gap_s"]])
        r["bad"] = bool(not np.isfinite(r["err_mm"]) or r["err_mm"] > limit)
    return R


def score(r, indicator, T, names=None):
    """Higher means less healthy."""
    if indicator == "lmin":
        return -r["lmin"]
    if indicator == "combined":
        v = [np.log(max(r[k], 1e-9) / T["q95"][k]) for k in names or T["members"] if np.isfinite(r[k])]
        return max(v) if v else float("nan")
    return r[indicator]


def freeze(R):
    out = {}
    for p in {r["platform"] for r in R}:
        X = [r for r in R if r["platform"] == p]
        y = np.array([r["bad"] for r in X])
        T = dict(members=members(p), q95={k: float(np.nanpercentile([r[k] for r in X if r["fault"] == "none"], 95)) for k in members(p)}, tau={})
        area = {}
        for k in members(p) + ["combined", "lmin"]:
            s = np.array([score(r, k, T) for r in X])
            T["tau"][k] = float(np.nanpercentile(s[~y], 95))
            if k != "lmin":
                ok = np.isfinite(s)
                area[k] = stats.auc(s[ok], y[ok], np.array([r["cluster"] for r in X])[ok])["v"]
        out[p] = dict(primary=max(area, key=area.get), **T)
    return out


def _scores(X, k, T, names=None):
    s = np.array([score(r, k, T, names) for r in X])
    return np.where(np.isfinite(s), s, np.inf)          # a missing indicator counts as a rejection


def holdout_interval(window):
    """Hand and 5 s holdout interval. A 2.5 s gap lies inside a 5 s gap and shares its cluster. Used for the post hoc row of Table 5."""
    _, ep, hand, a, _ = window.split("|")
    return f"{ep}:{hand}:{[lo for lo, hi in HOLDOUT[ep] if lo <= int(a) < hi][0]}"


def evaluate(R, p, T):
    """Entries of one column of Table 5."""
    X, T = [r for r in R if r["platform"] == p], T[p]
    y, cl = np.array([r["bad"] for r in X]), [r["cluster"] for r in X]
    s, f = _scores(X, T["primary"], T), _scores(X, "lmin", T)
    finite = lambda v: np.where(np.isinf(v), 1e12, v)
    flag = s > T["tau"][T["primary"]]
    healthy_bad = {r["window"] for r in X if r["fault"] == "none" and r["bad"]}
    out = dict(windows=len({r["window"] for r in X}), cases=len(X), primary=T["primary"], auc=stats.auc(finite(s), y, cl), fisher=stats.auc(finite(f), y, cl),
               auc_minus_fisher=stats.auc_difference(finite(s), finite(f), y, cl), recall=stats.ratio_ci(flag & y, y, cl), false_alarms=stats.ratio_ci(flag & ~y, ~y, cl),
               degraded_without_fault=float(np.mean([r["window"] in healthy_bad for r in X if r["bad"]])))
    out["criteria_met"] = bool(out["auc"]["ci"][0] > 0.5 and out["auc_minus_fisher"]["ci"][0] > 0 and out["false_alarms"]["v"] <= 0.10)
    if p == "umi":
        names = [k for k in T["members"] if k != "tgc_prior_mm"]
        z = _scores(X, "combined", T, names)
        out["no_reference"] = dict(auc=stats.auc(finite(z), y, [holdout_interval(r["window"]) for r in X]), recall=stats.ratio_ci((z > T["tau"]["combined"]) & y, y, cl))
    return out


def curves(R):
    """Error added by every fault, relative to the healthy calibration of the same gap: {(platform, gap, kind, size): paired result}"""
    out = {}
    for p in PLATFORMS:
        for g in (5.0, 2.5):
            X = [r for r in R if r["platform"] == p and r["gap_s"] == g]
            h = {r["window"]: r["err_mm"] for r in X if r["fault"] == "none"}
            for q in sorted({(r["fault"], r["size"]) for r in X}):
                Z = [r for r in X if (r["fault"], r["size"]) == q]
                out[(p, g, *q)] = stats.paired([r["err_mm"] for r in Z], [h[r["window"]] for r in Z], [r["cluster"] for r in Z])
    return out
