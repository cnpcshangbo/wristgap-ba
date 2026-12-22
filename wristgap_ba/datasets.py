"""The gaps of the weighting and fault studies (Sections 6 and 7) behind one interface.

A gap is identified by (platform, sequence, gap length in s, placement, index, added tilt in degrees)."""
import pickle
import zlib
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import euroc_io, paths, pinhole_frontend as pf, solver, trumi_io, tumvi_io, umi_pipeline as up

SEED = 20261222
PLATFORMS = ["umi", "trumi", "euroc", "tumvi"]
GAPS = [0.4, 1.0, 2.5, 5.0]
FLANK = 120
SPLITS = {"euroc": dict(sel=["MH_01"], eval=["MH_02", "MH_03", "MH_04", "MH_05"]),
          "tumvi": dict(sel=["room1"], eval=[f"room{i}" for i in range(2, 7)]),
          "trumi": dict(sel=["mapping"], eval=["demo_L", "demo_R"])}
TRUMI_PLACEMENTS = {0.4: 4, 1.0: 4, 2.5: 2, 5.0: 1}      # disjoint sets of gaps on the two demonstration sequences
TRUMI_SCALE = 3.2390244285925074                         # map scale from inertial and tag data
MIN_FLANK_SPEED = {"euroc": 0.15, "trumi": 0.03, "tumvi": 0.15}      # m/s, from flank poses only
BLOCK_S = 10.0


@lru_cache(maxsize=None)
def reader(platform):
    return {"trumi": lambda: trumi_io, "euroc": euroc_io.EurocIO, "tumvi": tumvi_io.TumviIO}[platform]()


# ---------- gap placement ----------
def place_gaps(n, valid, L, p_ref, dt, start, min_speed, pad=FLANK, max_gaps=12):
    """Evenly spaced gaps with `pad` clean frames on both sides. Gaps between static flanks are skipped."""
    def flank_speed(a):
        s = [np.linalg.norm(np.diff(p_ref[lo:hi], axis=0), axis=1) / dt for lo, hi in ((a - pad, a), (a + L, a + L + pad))]
        return float(np.median(np.concatenate(s)))
    c = [a for a in range(start, n - pad - 20 - L, L + pad) if valid[max(0, a - pad):min(n, a + L + pad)].all()]
    c = [a for a in c if flank_speed(a) >= min_speed]
    if len(c) > max_gaps:
        c = [c[i] for i in np.round(np.linspace(0, len(c) - 1, max_gaps)).astype(int)]
    return [(a, a + L) for a in c]


def first_start(gap, placement, dt=1001 / 30000):
    period = int(round(gap / dt)) + FLANK
    a = 200 + round(placement * period / TRUMI_PLACEMENTS[gap])
    while a - period >= FLANK + 5:
        a -= period
    return a


def _pack(P):
    """Tracks as flat arrays, which keeps the cache files small."""
    P = dict(P, wds=[dict(w) for w in P["wds"]])
    for w in P["wds"]:
        tracks = w.pop("tracks")
        w["_len"] = np.array([len(t) for t in tracks], np.int32)
        w["_obs"] = np.array([[o[0], o[1], o[2], *o[3], o[4], o[5]] for t in tracks for o in t], np.float64)
    return P


def _unpack(P):
    for w in P["wds"]:
        if "_obs" in w:
            obs, i, tracks = w.pop("_obs"), 0, []
            for n in w.pop("_len"):
                tracks.append([(int(r[0]), r[1], r[2], r[3:6], r[6], r[7]) for r in obs[i:i + n]])
                i += n
            w["tracks"] = tracks
    return P


def prepare(platform, seq, gap, placement=0):
    """Front end for all gaps of one length in one sequence; cached."""
    f = paths.CACHE / "gaps" / f"{platform}_{seq}_gap{gap}_p{placement}.pkl"
    if f.exists():
        return f
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)
    io = reader(platform)
    m = io.load_sequence_meta(seq)
    scale = TRUMI_SCALE if platform == "trumi" else 1.0
    L = int(round(gap / m["dt"]))
    gaps = place_gaps(m["n"], m["valid_pose"], L, m["p_slam"] * scale, m["dt"], first_start(gap, placement) if platform == "trumi" else 200, MIN_FLANK_SPEED[platform])
    out = dict(sc=None, wds=[], K=io.K_RECT, D=np.zeros(4), gaps=gaps, L=L, dt=m["dt"])
    if gaps:
        out["sc"], out["wds"] = pf.prepare_sequence_inputs(io, seq, gaps, scale, poison=True, flank_pad=FLANK)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as fo:
        pickle.dump(_pack(out), fo, protocol=5)
    tmp.rename(f)
    return f


@lru_cache(maxsize=1)
def load_gaps(platform, seq, gap, placement=0):
    return _unpack(pickle.load(prepare(platform, seq, gap, placement).open("rb")))


def sources(platform, split):
    """(sequence, gap length, placement) of every front end needed for a split."""
    return [(s, g, k) for s in SPLITS[platform][split] for g in GAPS for k in range(TRUMI_PLACEMENTS[g] if (platform, split) == ("trumi", "eval") else 1)]


def windows(platform, split):
    if platform == "umi":
        dev = [f"val24:{f}:{g}:{a}:{b}" for f in up.FOLDS for g in "AB" for a, b in up.FOLDS[f]]
        if split == "sel":
            return [("umi", s, 5.0, 0, 0, 0.0) for s in dev]
        hold = [f"holdout:{e}:{g}:{a}:{b}" for e in ("ep1", "ep2") for g in "AB" for a, b in up.HOLDOUT[e]]
        return [("umi", s, 5.0, 0, 0, 0.0) for s in hold] + [("umi", s, 5.0, 0, 0, t) for t in (1.0, 2.0, 3.0, 4.0, 5.0) for s in dev if "fold1" in s]
    return [(platform, s, g, k, i, 0.0) for s, g, k in sources(platform, split) for i in range(len(load_gaps(platform, s, g, k)["wds"]))]


# ---------- solver inputs ----------
@lru_cache(maxsize=2)
def umi_episode(unit, ep, first_pass):
    """Earlier front end of the primary rig with the first-pass trajectories of both hands."""
    E = up.build(unit, "MTEC")
    return E, {g: up.first_pass(E, ep, g, up.SOLVERS[first_pass])[0] for g in "AB"}


def umi_window(kind, name, g, a, b, tilt=0.0):
    """kind: val24 (name = fold), holdout or G2 (name = episode)"""
    unit, ep = (f"V_{name}", "ep1") if kind == "val24" else ("H" if kind == "holdout" else "G2", name)
    E, traj = umi_episode(unit, ep, "open" if kind == "G2" else "sealed")
    wi = up.window(E, ep, g, (a, b))
    wi["opposite"] = traj[up.other[g]]
    if tilt:
        wi["R_C"], wi["dR"] = add_tilt(wi["R_C"], wi["dR"], a, b, tilt)
    wi["cc"] = up.cube_anchors(wi, wi["opposite"]) or None
    return wi


def add_tilt(R_C, dR, a, b, degrees):
    """Orientation error about the camera x axis that rises to `degrees` at the middle of the gap and falls back to zero."""
    R_C, dR = R_C.copy(), dR.copy()
    s = np.sin(np.pi * (np.arange(b - a) + 0.5) / (b - a))
    for i in range(b - a):
        R_C[a + i] = R_C[a + i] @ Rot.from_rotvec(np.radians([degrees * s[i], 0.0, 0.0])).as_matrix()
    for k in range(a - 1, b):
        dR[k] = R_C[k].T @ R_C[k + 1]
    return R_C, dR


def window_inputs(key):
    platform, seq, gap, placement, i, tilt = key
    if platform == "umi":
        kind, name, g, a, b = seq.split(":")
        return dict(umi_window(kind, name, g, int(a), int(b), tilt), cluster=seq)
    P = load_gaps(platform, seq, gap, placement)
    sc, wd = P["sc"], P["wds"][i]
    return dict(sc=sc, wd=wd, R_C=sc["R_C_or"], dR=sc["dR_c_or"], K=P["K"], D=P["D"],
                cluster=f"{seq}|{int(0.5 * (wd['a'] + wd['b']) * P['dt'] // BLOCK_S)}")


def thin(key, wi, K):
    """Keep at most K landmarks per frame. Track priorities are random but fixed per gap, so the sets are nested in K."""
    def pick(tracks, seed_key):
        rng = np.random.default_rng([SEED, zlib.crc32(repr(seed_key).encode())])
        count, out = {}, []
        for ti in rng.permutation(len(tracks)):
            obs = []
            for o in tracks[ti]:
                if count.get(o[0], 0) < K:
                    count[o[0]] = count.get(o[0], 0) + 1
                    obs.append(o)
            if len(obs) >= 3:
                out.append((ti, obs))
        return [o for _, o in sorted(out, key=lambda x: x[0])]
    if K is None:
        return wi
    if key[0] == "umi":
        P, b, wc = wi["P"], wi["bdict"], wi["wc"]
        tracks = pick(wc["tr"], key[:2])
        c = up.initial_positions(tracks, wi["a"], wi["b"], P["d_ok"], b["c_known"], b["R_C_or"], P["d_K"], P["d_D"])
        return dict(wi, wc=dict(wc, tr=tracks, c_pnp=c))
    sc, wd = wi["sc"], wi["wd"]
    tracks = pick(wd["tracks"], key)
    c, _ = pf.init_cpu_pnp_smooth_pinhole(tracks, wd["a"], wd["b"], sc["non_hold"], sc["c_known"], sc["R_C_or"], wi["K"])
    return dict(wi, wd=dict(wd, tracks=tracks, c_init=c))


def solve(wi, w_min=1.0, w_max=1e7, **kw):
    """Returns (mean error in mm, solver diagnostics)."""
    kw = {"gamma_vis": 1.0, "w_min": w_min, "w_max": w_max, **kw}
    if "bdict" in wi:
        r = up.solve(wi, **kw)[2]
        return r["err"], r["diag"]
    sc, wd = wi["sc"], wi["wd"]
    c, *_, diag = solver.solve_gap(
        wd["tracks"], wd["a"], wd["b"], wd["ws"], wd["we"], sc["non_hold"], sc["c_known"], wi["R_C"], wi["dR"], sc["a_bar"], sc["B_bar"],
        sc["R_gc"], sc["sgn"], sc["b_a"], sc["g_w"], wd["gw_loc"], sc["l_ic"], sc["dt"], wi["K"], wi["D"], c_init_150=wd["c_init"],
        flank_rms_loc=wd["flank_rms"], edge_sigma_mps2=0.0, **kw)
    return float((np.linalg.norm(c - sc["p_ref"][wd["a"]:wd["b"]], axis=1) * 1000.0).mean()), diag
