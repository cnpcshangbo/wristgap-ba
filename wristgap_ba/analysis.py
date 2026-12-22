"""From per-gap errors to the numbers in the paper."""
import json

import numpy as np

from . import gate, stats, weighting as W
from .cli import read_csv
from .datasets import PLATFORMS

# ---------- front ends (Section 5) ----------
BLOCKS = [(45, 245), (500, 845), (1120, 1445), (1695, 2045)]         # disjoint intervals that contain the development gaps
SETS = {"holdout": lambda u: u == "H", "development": lambda u: u[0] == "V", "pooled": lambda u: u in "H" or u[0] == "V",
        "new_1s": lambda u: u == "G1", "holdout_2.5s": lambda u: u == "G2"}
BASE, MASK, MASK_TGC, FULL = ("D", 0), ("M", 0), ("MT", 0), ("MT", 1)
LADDER = [("mask", MASK, BASE), ("t_gc", MASK_TGC, MASK), ("cube", FULL, MASK_TGC), ("full", FULL, BASE)]
ADDED = [("mask", MASK, BASE), ("t_gc", ("T", 0), BASE), ("cube", ("D", 1), BASE)]
REMOVED = [("mask", FULL, ("T", 1)), ("t_gc", FULL, ("M", 1)), ("cube", FULL, MASK_TGC)]
DROPPED = [("exposure", ("MTE", 1), FULL), ("video", ("MTC", 1), FULL)]


def frontends(path, setting="main"):
    """{(front end, cube): {(unit, episode, hand, a, b): error}}"""
    T = {}
    for r in read_csv(path, ["err_mm"]):
        if r["setting"] == setting:
            T.setdefault((r["front_end"], int(r["cube"])), {})[r["unit"], r["ep"], r["hand"], int(r["a"]), int(r["b"])] = r["err_mm"]
    return T


def time_block(k):
    unit, ep, _, a, b = k
    return f"V{[i for i, (lo, hi) in enumerate(BLOCKS) if lo <= a and b <= hi][0]}" if unit[0] == "V" else f"{unit}:{ep}:{a}"


def select(T, name):
    return sorted(k for k in T[BASE] if SETS[name](k[0]))


def compare_frontends(T, name, a, b):
    """Error of a minus error of b, with hands x windows and with time blocks as clusters."""
    ks = select(T, name)
    ea, eb = [T[a][k] for k in ks], [T[b][k] for k in ks]
    r = stats.paired(ea, eb, ["|".join(map(str, k)) for k in ks])
    r["ci_time"] = stats.paired(ea, eb, [time_block(k) for k in ks])["ci"]
    r["p_sign_flip"], r["n_blocks"] = stats.sign_flip(np.subtract(ea, eb), [time_block(k) for k in ks])
    r["supported"] = r["ci"][1] < 0 and r["ci_time"][1] < 0
    r["harmful"] = r["ci"][0] > 0 and r["ci_time"][0] > 0
    return r


def stream_mean(T, v):
    """Mean over the four episode-hand streams of the holdout, the average used in Table 3."""
    s = {}
    for k in select(T, "holdout"):
        s.setdefault(k[1:3], []).append(T[v][k])
    return float(np.mean([np.mean(x) for x in s.values()]))


def example_windows(T):
    """Holdout gaps of Fig. 3: the largest baseline error, and the middle of the ranking by full front-end error."""
    ks = select(T, "holdout")
    first, order = max(ks, key=T[BASE].get), sorted(ks, key=T[FULL].get)
    second = order[len(order) // 2 - 1]
    return first, order[len(order) // 2] if second == first else second


# ---------- weighting (Section 6) ----------
class Weighting:
    def __init__(self, path, constants=None):
        self.C, self.T, self.cluster = constants or W.constants(), {p: {} for p in PLATFORMS}, {}
        for r in read_csv(path, ["err_mm", "gap_s", "tilt_deg"]):
            k = (r["window"], r["gap_s"], r["placement"], r["index"], r["tilt_deg"])
            self.T[r["platform"]].setdefault(k, {})[r["method"]] = r["err_mm"]
            self.cluster[r["platform"], k] = r["cluster"]

    def keys(self, p, subset=None):
        return [k for k in self.T[p] if subset is None or (k[1] == 5.0 if subset == "5s" else k[0].startswith("holdout"))]

    def errors(self, p, m, subset=None):
        return np.array([self.T[p][k][m if isinstance(m, str) else W.label(m)] for k in self.keys(p, subset)])

    def compare(self, p, a, b, subset=None):
        return stats.paired(self.errors(p, a, subset), self.errors(p, b, subset), [self.cluster[p, k] for k in self.keys(p, subset)])

    def versus(self, p, m, subset=None):
        return self.compare(p, W.VCE, m, subset)

    def worst_transfer(self, p):
        """Largest cost among the constants of the three other datasets, chosen after the fact."""
        return min((dict(self.versus(p, W.transferred(self.C, a, p)), source=a) for a in PLATFORMS if a != p), key=lambda r: r["diff"])

    def oracle(self, p):
        """Best constant with knowledge of the evaluation errors."""
        M = {W.label(m): m for m in [W.fixed(w) for w in W.ORACLE_GRID] + [W.tuned(self.C, p)] + [W.transferred(self.C, a, p, s) for a in PLATFORMS if a != p for s in (False, True)]}
        return self.versus(p, min(M, key=lambda m: self.errors(p, m).mean()))


WEIGHTING_ROWS = [("tuned", lambda S, p: S.versus(p, W.tuned(S.C, p))), ("worst_transfer", lambda S, p: S.worst_transfer(p))] + \
    [(k, lambda S, p, k=k: S.versus(p, W.kernel_tuned(S.C, p, k))) for k in W.KERNELS] + \
    [("count", lambda S, p: S.versus(p, W.COUNT)), ("li_once", lambda S, p: S.versus(p, "li_once")), ("li_scaled", lambda S, p: S.versus(p, "li_scaled"))]


def landmark_limit(path, p="umi"):
    """Counts minus exact redundancy for every limit on the visible landmarks."""
    T = {}
    for r in read_csv(path, ["err_mm"]):
        if r["platform"] == p:
            T.setdefault(int(r["max_landmarks"]), {}).setdefault((r["window"], r["gap_s"], r["placement"], r["index"], r["tilt_deg"], r["cluster"]), {})[r["method"]] = r["err_mm"]
    return {K: stats.paired([v["count_1"] for v in t.values()], [v["vce_1"] for v in t.values()], [k[-1] for k in t]) for K, t in sorted(T.items())}


def feedback_rows(path):
    """{dataset: rows}; windows of the primary rig with all landmarks are kept apart because their redundancy is out of range."""
    out = {}
    for r in json.loads(open(path).read())["rows"]:
        out.setdefault("umi_all_landmarks" if r["key"][0] == "umi" and r["key"][-1] is None else r["key"][0], []).append(r)
    return out


def calibration_check(path, thresholds=None):
    R, T = gate.load(path), thresholds or gate.thresholds()
    return R, {p: gate.evaluate(R, p, T) for p in PLATFORMS}
