"""Weighting methods of Section 4.3 and the constants chosen on the selection splits.

A method is a dict: kind vce | count | fixed | li_once | li_staged | li_scaled, plus gamma, w, kernel, scale."""
import json

import numpy as np

from . import datasets as D, paths

DT = dict(umi=1 / 30, trumi=1001 / 30000, euroc=0.05, tumvi=0.05)
NOISE = dict(umi=2.052e-3, trumi=1.754e-2, euroc=2.0e-3, tumvi=1.4e-3)      # accelerometer noise density, m/s^2/sqrt(Hz)
KERNELS = dict(cauchy=2.3849, dcs=1.0, barron=1.0)                          # default scales
W_GRID = [250.0 * 2 ** (k / 2) for k in range(23)]
KERNEL_GRID = [10 ** (k / 2) for k in range(-4, 7)]
LI_GRID = [2 ** (k / 2) for k in range(-12, 13)]
ORACLE_GRID = [250.0 * 2 ** k for k in range(12)]
LI_START_PX = 1.5
VCE, COUNT = dict(kind="vce", gamma=1.0), dict(kind="count", gamma=1.0)
LI = {k: dict(kind=k) for k in ("li_once", "li_staged", "li_scaled")}


def nominal_weight(platform):
    """1 px over the nominal acceleration noise after the triangular average, in solver units."""
    sigma_a = NOISE[platform] * (2 / (3 * DT[platform])) ** 0.5
    return 1.0 / (sigma_a * DT[platform] ** 2)


def fixed(w, kernel=None, scale=None):
    return dict(kind="fixed", w=float(w), **(dict(kernel=kernel, scale=float(scale)) if kernel else {}))


def label(m):
    if m["kind"] == "fixed":
        return f"fixed_{m['w']:.6g}" + (f"_{m['kernel']}{m['scale']:.6g}" if m.get("kernel") else "")
    return m["kind"] if m["kind"].startswith("li") else f"{m['kind']}_{m['gamma']:.6g}"


def constants(path=None):
    """config/constants.json: tuned weight and kernel scales per dataset, scale factor of the rule of Li et al."""
    return json.loads((path or paths.CONFIG / "constants.json").read_text())


def tuned(C, p):
    return fixed(C["weight"][p])


def transferred(C, source, target, rescale=False):
    return fixed(C["weight"][source] * (nominal_weight(target) / nominal_weight(source) if rescale else 1.0))


def kernel_tuned(C, p, k):
    return fixed(C["weight"][p], k, C["kernel_scale"][p][k])


def evaluation_methods(C, p):
    src = [a for a in D.PLATFORMS if a != p]
    M = [VCE, COUNT, tuned(C, p)] + [transferred(C, a, p, r) for r in (False, True) for a in src] + [kernel_tuned(C, p, k) for k in KERNELS]
    M += [fixed(w) for w in ORACLE_GRID] + list(LI.values())
    return list({label(m): m for m in M}.values())


def run(key, wi, methods, li_scale=1.0):
    """{label: (error in mm, final weight)}. Stages 1 and 2 do not depend on the method and are shared."""
    out, prefix, first = {}, {}, None
    for m in methods:
        k = m["kind"]
        if k == "li_staged":
            e, d = D.solve(wi, mode="count", li_wnom=nominal_weight(key[0]))
        elif k.startswith("li"):
            first = first or li_first_solve(key, wi)
            w = first["w"] * (li_scale if k == "li_scaled" and np.isfinite(first["sigma_px"]) else 1.0)
            e, d = D.solve(wi, mode="fixed", w_fixed=float(np.clip(w, 1, 1e7)), prefix=prefix)
        elif k == "fixed":
            e, d = D.solve(wi, mode="fixed", w_fixed=m["w"], prefix=prefix, **(dict(kernel=m["kernel"], kernel_scale=m["scale"]) if m.get("kernel") else {}))
        else:
            e, d = D.solve(wi, mode=k, gamma_vis=m["gamma"], prefix=prefix)
        out[label(m)] = (e, float(d["w_final"]))
    return out


def li_first_solve(key, wi):
    """Solve at the published start value and evaluate Eq. 5. Without landmarks the rule is undefined and the start weight is kept."""
    from .solver import li_weight
    w0 = LI_START_PX * nominal_weight(key[0])
    e, d = D.solve(wi, mode="fixed", w_fixed=float(np.clip(w0, 1, 1e7)))
    if d["v4"] is None:
        return dict(err_start=e, w=w0, sigma_px=float("nan"), sigma_new_px=float("nan"))
    w, s, sp, _ = li_weight(d["v4"]["li"], nominal_weight(key[0]))
    return dict(err_start=e, w=w, sigma_px=s, sigma_new_px=sp)
