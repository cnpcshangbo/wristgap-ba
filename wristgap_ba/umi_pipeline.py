"""Front-end study on the primary rig (Section 5): build a front end for a set of masked gaps, solve, score."""
import os
import pickle
from functools import lru_cache

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

from . import calibration, features, imu, paths, rig, solver, umi_frontend as fe

SIGMA_CUBE = 0.025
# Development set: three folds of four gaps on ep1
FOLDS = {"fold1_core": [(75, 225), (600, 750), (1200, 1350), (1800, 1950)],
         "fold2_hi": [(95, 245), (695, 845), (1120, 1270), (1895, 2045)],
         "fold3_alt": [(45, 195), (500, 650), (1295, 1445), (1695, 1845)]}
HOLDOUT = {"ep1": [(300, 450), (900, 1050), (1500, 1650), (2100, 2250)], "ep2": [(100, 250), (350, 500)]}
_BETWEEN = {"ep1": [(245, 300), (450, 500), (845, 900), (1050, 1120), (1445, 1500), (1650, 1695), (2045, 2100)],
            "ep2": [(0, 100), (250, 350), (500, 593)]}
SHORT_1S = {e: [((lo + hi) // 2 - 15, (lo + hi) // 2 + 15) for lo, hi in v] for e, v in _BETWEEN.items()}
SHORT_2S5 = {e: [(a + 37, a + 112) for a, _ in v] for e, v in HOLDOUT.items()}
SHORT_2S5["ep2"][0] = (135, 210)    # moved by two frames: hand B has no reference pose at frame 136
# unit -> [(episode, scored gaps, further masked gaps, phase)]
UNITS = {f"V_{f}": [("ep1", w, HOLDOUT["ep1"], "val")] for f, w in FOLDS.items()}
UNITS["H"] = [(e, HOLDOUT[e], [], "real") for e in ("ep1", "ep2")]
UNITS["G1"] = [(e, SHORT_1S[e], [], "real") for e in ("ep1", "ep2")]
UNITS["G2"] = [(e, SHORT_2S5[e], [], "real") for e in ("ep1", "ep2")]
# front end -> (video, exposure timestamps, finger-tag mask, cross-hand t_gc). Cube anchors are a solver input.
FRONT_ENDS = {"D": ("640", 0, 0, 0), "M": ("640", 0, 1, 0), "T": ("640", 0, 0, 1), "MT": ("640", 0, 1, 1), "E": ("640", 1, 0, 0),
              "C": ("640_sharp", 0, 0, 0), "MTE": ("640", 1, 1, 1), "MTC": ("640_sharp", 0, 1, 1), "MTEC": ("640_sharp", 1, 1, 1)}
# main: Section 5. open: Sections 6 and 7. sealed: first pass of the earlier front end used in Sections 6 and 7.
SOLVERS = {"main": dict(mode="vce", gamma_vis=1.5, w_min=500., w_max=25000.),
           "open": dict(mode="vce", gamma_vis=1.0, w_min=1., w_max=1e7),
           "sealed": dict(mode="vce_gravity", gamma_vis=1.5, w_min=500., w_max=25000., dg_coeff=1.0)}
other = {"A": "B", "B": "A"}


@lru_cache(maxsize=1)
def _tables():
    t = pq.read_table(paths.UMI_DATASET / "data/chunk-000/file-000.parquet")
    return {g: np.stack(t[f"observation.gripper_{g}.pose_world"].to_numpy()) for g in "AB"}, np.stack(t["pose_source"].to_numpy())


def raw(ep):
    """(frames, frame times, {hand: reference poses, pose source, IMU})"""
    poses, source = _tables()
    off, n = rig.EP_CFG[ep]["off"], rig.EP_CFG[ep]["n"]
    d = paths.episode_dir(ep)
    t = pq.read_table(d / "trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
    out = {}
    for i, g in enumerate("AB"):
        P = poses[g][off:off + n]
        s = pq.read_table(d / f"imu/{rig.IMU_KEY[g]}.parquet")
        out[g] = dict(p_ref=P[:, :3].copy(), R_ref=Rot.from_quat(P[:, 3:7]).as_matrix(), ps=source[off:off + n, i].copy(), u=s["t_rel_s"].to_numpy(),
                      gyro=np.column_stack([s[f"gyro_{x}"].to_numpy() for x in "xyz"]), acc=np.column_stack([s[f"accel_{x}"].to_numpy() for x in "xyz"]))
    return n, t, out


def _flank_stats(b, d, ws, we):
    if b["use_nonunif"]:
        return fe.compute_flank_noise_and_gravity_nonunif(b["p_anc"], b["R_anc"], b["a_bar_g"], b["B_bar_g"], b["clip"], b["sgn"], b["b_a"],
                                                          b["g_w"], b["t_gi"], d.dt, d.ok, ws, we, b["am"], b["a0"], b["ap"])
    return imu.compute_flank_noise_and_gravity(b["p_anc"], b["R_anc"], b["a_bar_g"], b["B_bar_g"], b["clip"], b["sgn"], b["b_a"], b["g_w"],
                                               b["t_gi"], d.dt, d.ok, ws, we)


def build(unit, name):
    """Calibration, tracks and initial positions of one unit; cached. Reference poses in the gaps are kept only for scoring."""
    f = paths.CACHE / "umi" / f"frontend_{unit}_{name}.pkl"
    if f.exists():
        return pickle.load(f.open("rb"))
    out = build_uncached(unit, name)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    with tmp.open("wb") as fo:
        pickle.dump(out, fo, protocol=5)
    tmp.rename(f)
    return out


def build_uncached(unit, name, load=raw):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    video_mode, use_exposure, use_mask, use_tgc = FRONT_ENDS[name]
    corrected, episodes = {}, {}
    for ep, gaps, extra, phase in UNITS[unit]:
        n, t, data = load(ep)
        hold = np.zeros(n, bool)
        for a, b in (extra or gaps):
            hold[a:b] = True
        ds, video, cut, bd, pairs, tc, tags = {}, {}, {}, {}, {}, {}, {}

        def fit(g, handeye):
            meta = calibration.run_calibration(ds[g], pairs[g], handeye, tc_ms_arr=tc[g])
            bd[g] = fe.bridge_gap(ds[g], meta, tc_ms_arr=tc[g])

        for g in "AB":
            r = data[g]
            ds[g] = rig.make_dataset_ns(ep, g, phase, r["p_ref"], r["R_ref"], r["ps"], t, r["u"], r["gyro"], r["acc"], hold, gaps, poison=True)
            video[g] = fe.load_video(ep, g, video_mode)[0]
            tags[g] = fe.scan_tags(ep, g)
            cut[g] = fe.finger_tag_cut(tags[g], g)[0] if use_mask else rig.MASK_X[g]
            tc[g] = fe.load_exposure_mid_ms(ep, g) if use_exposure else None
            cv2.setRNGSeed(0)
            pairs[g] = fe.match_pairs(ds[g], video[g], cut[g])
            fit(g, dict(corrected[g]) if g in corrected else rig.load_handeye(g))
        delta = {}
        for g in "AB":
            o = ds[other[g]]
            opp = fe.interp_opp_trajectory_to_tcam(o.p, o.R, o.t, bd[g]["t_cam"], o.ok)
            delta[g], info = fe.estimate_cross_cube_tgc_offset(tags[g], ds[g], bd[g], *opp, g, *fe.load_calib_scaled(g, tags[g]["scale"]))
            if ep == "ep1":
                corrected[g] = rig.load_handeye(g)
                if use_tgc and info["used"]:
                    corrected[g] = dict(Rgc=corrected[g]["Rgc"].copy(), tgc=corrected[g]["tgc"] + delta[g])
                    fit(g, corrected[g])
                    delta[g] = np.zeros(3)
        G = {}
        for g in "AB":
            d, b, windows = ds[g], bd[g], {}
            for a, e in gaps:
                ws, we = rig.get_window_span(d, a, e, span_clip=True)
                cv2.setRNGSeed(0)
                tracks = fe.build_tracks(video[g], ws, we, d.K, d.D, cut[g], b["R_C_or"], b["dR_c_or"])
                gw, rms = _flank_stats(b, d, ws, we)
                windows[(a, e)] = dict(ws=ws, we=we, tr=tracks, gw_loc=gw, flank_rms=rms,
                                       c_pnp=initial_positions(tracks, a, e, d.ok, b["c_known"], b["R_C_or"], d.K, d.D))
            G[g] = dict(b=b, wc=windows, d_ok=d.ok, d_dt=d.dt, d_K=d.K, d_D=d.D, p_in=d.p, R_in=d.R, p_ref=data[g]["p_ref"], R_ref=data[g]["R_ref"], delta=delta[g])
        episodes[ep] = dict(G=G, wins=list(gaps), t=t)
    return episodes


def initial_positions(tracks, a, e, ok, c_known, R_C, K, D):
    return features.init_cpu_pnp_smooth([[(o[0], o[4], o[5], o[3], None) for o in t] for t in tracks], a, e, ok, c_known, R_C, K, D)


def window(E, ep, g, w):
    """Solver inputs of one gap, in the form shared with the weighting and fault studies."""
    S = E[ep]["G"][g]
    b = S["b"]
    return dict(P=dict(d_ok=S["d_ok"], d_dt=S["d_dt"], d_K=S["d_K"], d_D=S["d_D"]), bdict=b, wc=S["wc"][w], R_C=b["R_C_or"], dR=b["dR_c_or"],
                cc=None, t_frames=E[ep]["t"], p_ref=S["p_ref"], a=w[0], b=w[1], g=g, ep=ep, delta=S["delta"])


def solve(wi, **kw):
    """Returns (positions, rotations, record) for the gap; positions are those of the gripper at the reference timestamps."""
    P, b, wc, a, e = wi["P"], wi["bdict"], wi["wc"], wi["a"], wi["b"]
    c, R_C, npts, nobs, _, _, _, diag = solver.solve_gap(
        wc["tr"], a, e, wc["ws"], wc["we"], P["d_ok"], b["c_known"], wi["R_C"], wi["dR"], b["a_bar_g"], b["B_bar_g"], b["R_gc"], b["sgn"],
        b["b_a"], b["g_w"], wc["gw_loc"], b["l_ic"], P["d_dt"], P["d_K"], P["d_D"], c_init_150=wc["c_pnp"], flank_rms_loc=wc["flank_rms"],
        am=b["am"], a0_st=b["a0"], ap=b["ap"], dt_steps=b["dt_steps"], cc_anchors=wi["cc"] or None, edge_sigma_mps2=0.45, **kw)
    R_G = np.einsum("nij,kj->nik", R_C, b["R_gc"])
    p, R = b["p_anc"].copy(), b["R_anc"].copy()
    p[a:e], R[a:e] = c - np.einsum("nij,j->ni", R_G, b["t_gc"]), R_G
    p, R = fe.shift_holdout_readout_perframe(p, R, wi["t_frames"], a, e, b["tc_vec"] if b["use_nonunif"] else b["tc"])
    assert np.isfinite(p).all()
    err = np.linalg.norm(p - wi["p_ref"][a:e], axis=1) * 1000
    return p, R, dict(err=float(err.mean()), npts=int(npts), nobs=int(nobs), diag=diag)


def first_pass(E, ep, g, settings):
    """Trajectory of one hand with every gap filled by a solve without cube anchors, and the record of every gap."""
    S = E[ep]["G"][g]
    p, R, ok, rec = S["p_in"].copy(), S["R_in"].copy(), S["d_ok"].copy(), {}
    for w in E[ep]["wins"]:
        p[w[0]:w[1]], R[w[0]:w[1]], rec[w] = solve(window(E, ep, g, w), **settings)
        rec[w]["p"] = p[w[0]:w[1]].copy()
        ok[w[0]:w[1]] = True
    return (p, R, ok), rec


def cube_anchors(wi, opposite, R_C=None):
    """Weak position constraints from the cube on the other gripper, given that gripper's estimated trajectory."""
    b, g = wi["bdict"], wi["g"]
    tags = fe.scan_tags(wi["ep"], g)
    opp = fe.interp_opp_trajectory_to_tcam(opposite[0], opposite[1], wi["t_frames"], b["t_cam"], opposite[2])
    return fe.build_cross_cube_anchors_for_window(tags, g, wi["a"], wi["b"], wi["R_C"] if R_C is None else R_C, b["R_gc"], wi["delta"], *opp,
                                                  *fe.load_calib_scaled(g, tags["scale"]), sigma_cc_m=SIGMA_CUBE, max_reproj_640=5.0, max_depth_m=0.65)


def evaluate(unit, name, setting):
    """One row per hand, gap and cube-anchor switch."""
    E, kw, rows = build(unit, name), SOLVERS[setting], []
    for ep in E:
        P = {g: first_pass(E, ep, g, kw) for g in "AB"}
        for g in "AB":
            for w in E[ep]["wins"]:
                wi = window(E, ep, g, w)
                wi["cc"] = cube_anchors(wi, P[other[g]][0])
                r0 = P[g][1][w]
                r1 = solve(wi, **kw)[2] if wi["cc"] else r0
                for cube, r in ((0, r0), (1, r1)):
                    rows.append(dict(unit=unit, front_end=name, setting=setting, ep=ep, hand=g, a=w[0], b=w[1], cube=cube, err_mm=r["err"],
                                     n_anchors=len(wi["cc"]) if cube else 0))
    return rows
