"""Injected calibration faults and the indicators that might reveal them (Section 7).

A fault corrupts the calibration after it was estimated. Tracks stay as they are; everything the solver derives from the
calibration (bridged rotation, preintegration, gravity, flank noise, initial positions, cube anchors) is recomputed.
On the primary rig the gripper-camera transform is corrupted, elsewhere the camera-IMU transform."""
import zlib
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import datasets as D, imu, pinhole_frontend as pf, rig, umi_frontend as fe, umi_pipeline as up

G0 = 9.81
TRANSLATION_MM, ROTATION_DEG, OFFSET_MS, DRAWS = [10, 25, 50, 100, 200], [0.5, 1, 2, 5], [-20, -10, -5, 5, 10, 20], 3
HEALTHY = ("none", 0.0, 0)


def fault_grid():
    return [HEALTHY] + [("t", float(m), d) for m in TRANSLATION_MM for d in range(DRAWS)] + \
        [("R", float(m), d) for m in ROTATION_DEG for d in range(DRAWS)] + [("dt", float(m), 0) for m in OFFSET_MS]


def _direction(key, kind, draw):
    v = np.random.default_rng([D.SEED, zlib.crc32(repr((key, kind, draw)).encode())]).normal(size=3)
    return v / np.linalg.norm(v)


def _delta(key, fault):
    kind, size, draw = fault
    dR, dt, ms = np.eye(3), np.zeros(3), 0.0
    if kind == "t":
        dt = _direction(key, "t", draw) * size * 1e-3
    elif kind == "R":
        dR = Rot.from_rotvec(_direction(key, "R", draw) * np.radians(size)).as_matrix()
    elif kind == "dt":
        ms = size
    return dR, dt, ms


@lru_cache(maxsize=2)
def _raw_umi(ep):
    return up.raw(ep)


def _rebridge(R_anc, dR, a, b):
    """Integrate the rotation across the gap and spread the mismatch at the far end."""
    R, F = R_anc.copy(), [R_anc[a - 1]]
    for k in range(a - 1, b):
        F.append(F[-1] @ dR[k])
    d, L = Rot.from_matrix(F[-1].T @ R_anc[b]).as_rotvec(), b - a + 1
    for i in range(b - a):
        R[a + i] = F[i + 1] @ Rot.from_rotvec((i + 1) / L * d).as_matrix()
    return R


def umi_fault(wi, key, fault):
    if fault[0] == "none":
        return wi
    dR, dt, ms = _delta(key, fault)
    b, wc, P, a, e = dict(wi["bdict"]), dict(wi["wc"]), wi["P"], wi["a"], wi["b"]
    b["R_gc"], b["t_gc"] = b["R_gc"] @ dR, b["t_gc"] + dt
    b["l_ic"] = b["t_gc"] - b["t_gi"]
    b["c_known"] = b["p_anc"] + np.einsum("nij,j->ni", b["R_anc"], b["t_gc"])
    if ms:
        n, _, raw = _raw_umi(wi["ep"])
        r, ti = raw[wi["g"]], b["ti"] + ms
        lo, hi = max(0, wc["ws"] - 3), min(n, wc["we"] + 3)
        tc, gyro = b["t_cam"][lo:hi], r["gyro"] * b["gain"]
        dRg = b["dR_g_or"].copy()
        dRg[lo:hi - 1] = b["R_gi"] @ rig.integrate_gyro_steps(r["u"], gyro, tc + ti * 1e-3, bias=b["b_g"]) @ b["R_gi"].T
        b["dR_g_or"] = dRg
        A, B, _, clip, *_ = fe.preintegrate_accel_body_triangular_nonunif(r["u"], gyro, r["acc"], tc, ti, b["b_g"], b["R_gi"], P["d_dt"])
        for k, v in (("a_bar_g", A), ("B_bar_g", B), ("clip", clip)):
            q = b[k].copy()
            q[lo + 1:hi - 1] = v[1:-1]
            b[k] = q
        b["R_G_or"] = _rebridge(b["R_anc"], dRg, a, e)
    b["dR_c_or"] = np.einsum("ji,njk,kl->nil", b["R_gc"], b["dR_g_or"], b["R_gc"])
    b["R_C_or"] = b["R_G_or"] @ b["R_gc"]
    gw, rms = fe.compute_flank_noise_and_gravity_nonunif(b["p_anc"], b["R_anc"], b["a_bar_g"], b["B_bar_g"], b["clip"], b["sgn"], b["b_a"], b["g_w"],
                                                         b["t_gi"], P["d_dt"], P["d_ok"], wc["ws"], wc["we"], b["am"], b["a0"], b["ap"])
    wc.update(gw_loc=gw, flank_rms=rms, c_pnp=up.initial_positions(wc["tr"], a, e, P["d_ok"], b["c_known"], b["R_C_or"], P["d_K"], P["d_D"]))
    out = dict(wi, bdict=b, wc=wc, R_C=b["R_C_or"], dR=b["dR_c_or"])
    out["cc"] = up.cube_anchors(out, wi["opposite"]) or None
    return out


def _flank_rotations(sc):
    R = sc["R_C_or"].copy()
    R[~sc["non_hold"]] = np.nan
    return R


def camera_imu_fault(wi, key, fault):
    if fault[0] == "none":
        return wi
    dR, dt, ms = _delta(key, fault)
    sc, wd = dict(wi["sc"]), dict(wi["wd"])
    a, e, R_ci = wd["a"], wd["b"], sc["R_ci"]
    Q = R_ci @ dR @ R_ci.T
    sc["R_ci"], sc["t_gi"] = R_ci @ dR, sc["t_gi"] + dt
    sc["l_ic"] = -sc["t_gi"]
    dRc = sc["dR_c_or"]
    if fault[0] == "R":
        dRc = np.einsum("ij,njk,lk->nil", Q, dRc, Q)
        sc["a_bar"], sc["B_bar"] = sc["a_bar"] @ Q.T, np.einsum("ij,njk->nik", Q, sc["B_bar"])
    elif ms:
        m, td = D.reader(key[0]).load_sequence_meta(key[1]), sc["td_g"] + ms
        lo, hi = max(0, wd["ws"] - 3), min(sc["n"], wd["we"] + 3)
        tf, dRc = m["t_frames"][lo:hi], dRc.copy()
        dRc[lo:hi - 1] = R_ci @ rig.integrate_gyro_steps(m["t_imu"], m["gyro"], tf + td * 1e-3, bias=sc["b_g"]) @ R_ci.T
        A, B, _, _ = imu.preintegrate_accel_body_triangular(m["t_imu"], m["gyro"], m["acc"], tf, td, sc["b_g"], R_ci)
        for k, v in (("a_bar", A), ("B_bar", B)):
            q = sc[k].copy()
            q[lo + 1:hi - 1] = v[1:-1]
            sc[k] = q
    R_C = _rebridge(sc["R_C_or"], dRc, a, e) if fault[0] != "t" else sc["R_C_or"]
    gw, rms = pf.compute_flank_noise_and_gravity_multiscale(sc["c_known"], _flank_rotations(sc), sc["a_bar"], sc["B_bar"], np.zeros(sc["n"], bool), sc["sgn"],
                                                            sc["b_a"], sc["g_w"], sc["t_gi"], sc["dt"], sc["non_hold"], wd["ws"], wd["we"], H=10)
    if fault[0] != "t":
        wd["c_init"], _ = pf.init_cpu_pnp_smooth_pinhole(wd["tracks"], a, e, sc["non_hold"], sc["c_known"], R_C, wi["K"])
    wd.update(gw_loc=gw, flank_rms=float(rms))
    sc.update(dR_c_or=dRc, R_C_or=R_C)
    return dict(wi, sc=sc, wd=wd, R_C=R_C, dR=dRc)


# ---------- indicators: flank frames only ----------
def _reprojection(tracks, ok, a, e, c, R, fx, clip=30.0, cap=600, min_parallax_deg=1.0):
    """RMS and median reprojection error of landmarks triangulated from the flank poses."""
    T = [t for t in ([o for o in t if ok[o[0]] and not (a <= o[0] < e)] for t in tracks) if len(t) >= 4]
    T.sort(key=lambda t: -len(t))
    errors = []
    for t in T[:cap]:
        fi = np.array([o[0] for o in t])
        d = np.einsum("nij,nj->ni", R[fi], np.array([o[3] for o in t], float))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        if np.degrees(np.arccos(np.clip((d @ d.T).min(), -1, 1))) < min_parallax_deg:
            continue
        M = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
        try:
            X = np.linalg.solve(M.sum(0), np.einsum("nij,nj->i", M, c[fi]))
        except np.linalg.LinAlgError:
            continue
        Xc = np.einsum("nji,nj->ni", R[fi], X - c[fi])
        z = np.where(np.abs(Xc[:, 2]) < 1e-6, 1e-6, Xc[:, 2])
        xy = np.array([[o[1], o[2]] for o in t], float)
        errors.append(np.where(Xc[:, 2] > 0.05, fx * np.hypot(Xc[:, 0] / z - xy[:, 0], Xc[:, 1] / z - xy[:, 1]), clip))
    if not errors:
        return float("nan"), float("nan")
    e = np.concatenate(errors)
    return float(np.sqrt(np.mean(np.minimum(e, clip) ** 2))), float(np.median(e))


def _innovation(p, R, dR, a_bar, B_bar, sgn, b_a, t_gi, dt, ok, ws, a):
    """RMS difference between IMU prediction and flank poses over spans of 1/3 s: rotation (deg) and acceleration (m/s^2)."""
    H = max(3, int(round(1 / 3 / dt)))
    T, rot, acc = H * dt, [], []
    w = np.concatenate([np.arange(1, H + 1), np.arange(H - 1, 0, -1)]).astype(float)
    w /= w.sum()
    for k in range(ws, a - H):
        if ok[k:k + H + 1].all():
            Q = np.eye(3)
            for j in range(k, k + H):
                Q = Q @ dR[j]
            rot.append(np.degrees(np.linalg.norm(Rot.from_matrix(Q.T @ R[k].T @ R[k + H]).as_rotvec())))
    for k in range(max(ws + H, H + 1), a - H):
        s = slice(k - H + 1, k + H)
        if ok[k - H:k + H + 1].all():
            a_pose = (p[k + H] - 2 * p[k] + p[k - H]) / T ** 2
            ddR = (R[k + H] - 2 * R[k] + R[k - H]) / T ** 2
            v = sgn * np.einsum("nij,nj->ni", R[s], a_bar[s]) - np.einsum("nij,njk,k->ni", R[s], B_bar[s], b_a)
            acc.append(a_pose - (v * w[:, None]).sum(0) + ddR @ t_gi)
    acc = np.array(acc)
    return (float(np.sqrt(np.mean(np.square(rot)))) if len(rot) >= 5 else float("nan"),
            float(np.sqrt(np.mean(np.sum((acc - np.median(acc, 0)) ** 2, 1)))) if len(acc) >= 5 else float("nan"))


def _fisher(R, a_bar, B_bar, sgn, b_a, ok, ws, a):
    """Smallest eigenvalue of the accelerometer information on tilt and bias before the gap."""
    F, n = np.zeros((6, 6)), 0
    for t in range(max(ws, 1), a):
        if ok[t]:
            q = R[t] @ (sgn * a_bar[t] - B_bar[t] @ b_a)
            J = np.hstack([-np.array([[0, -q[2], q[1]], [q[2], 0, -q[0]], [-q[1], q[0], 0]]) / G0, R[t]])
            F += J.T @ J
            n += 1
    return float(np.linalg.eigvalsh(F / n)[0]) if n >= 10 else float("nan")


def indicators(wi, memo):
    if "bdict" in wi:
        b, wc, P = wi["bdict"], wi["wc"], wi["P"]
        a, e, ws, tracks, ok = wi["a"], wi["b"], wc["ws"], wc["tr"], P["d_ok"]
        p, R, A, B, b_a, t_gi, dt = b["p_anc"], b["R_anc"], b["a_bar_g"], b["B_bar_g"], b["b_a"], b["t_gi"], P["d_dt"]
        R_cam, c, dR, sgn, fx, gw = R @ b["R_gc"], b["c_known"], b["dR_g_or"], b["sgn"], P["d_K"][0, 0], wc["gw_loc"]
        ok_imu = ok & ~b["clip"]
        vis = _reprojection(tracks, ok, a, e, c, R_cam, fx)
    else:
        sc, wd = wi["sc"], wi["wd"]
        a, e, ws, tracks, ok = wd["a"], wd["b"], wd["ws"], wd["tracks"], sc["non_hold"]
        p, R, A, B, b_a, t_gi, dt = sc["c_known"], _flank_rotations(sc), sc["a_bar"], sc["B_bar"], sc["b_a"], sc["t_gi"], sc["dt"]
        dR, sgn, fx, gw, ok_imu = wi["dR"], sc["sgn"], wi["K"][0, 0], wd["gw_loc"], ok
        if "vis" not in memo:       # the reference pose is the camera, so a camera-IMU fault cannot change this value
            memo["vis"] = _reprojection(tracks, ok, a, e, p, R, fx)
        vis = memo["vis"]
    rot, acc = _innovation(p, R, dR, A, B, sgn, b_a, t_gi, dt, ok, ws, a)
    out = dict(vis_rms=vis[0], vis_med=vis[1], g_dev=float(abs(np.linalg.norm(gw) - G0)), innov_rot=rot, innov_acc=acc, lmin=_fisher(R, A, B, sgn, b_a, ok_imu, ws, a))
    if "bdict" in wi:
        out["tgc_prior_mm"] = float(np.linalg.norm(wi["bdict"]["t_gc"] - rig.load_handeye(wi["g"])["tgc"]) * 1000)
    return out


def tasks(platform, split):
    """Gaps of 2.5 and 5 s. Keys of the primary rig are (set, fold or episode, hand, a, b)."""
    if platform != "umi":
        return [(platform, k) for k in D.windows(platform, split) if k[2] in (2.5, 5.0)]
    keys = [k[1].split(":") for k in D.windows("umi", split) if k[5] == 0]
    T = [("umi", (s, e, g, int(a), int(b))) for s, e, g, a, b in keys]
    return T + [("umi", ("G2", e, g, *w)) for e in up.SHORT_2S5 for g in "AB" for w in up.SHORT_2S5[e] if split == "eval"]


def run_window(task, faults=None):
    platform, key = task
    if platform == "umi":
        base, cluster = D.umi_window(*key), f"{key[1]}:{key[2]}:{key[3]}"
    else:
        base = D.window_inputs(key)
        cluster = base["cluster"]
    rows, memo = [], {}
    for f in faults or fault_grid():
        r = dict(platform=platform, window="|".join(map(str, key)), gap_s=(2.5 if key[0] == "G2" else 5.0) if platform == "umi" else key[2],
                 cluster=cluster, fault=f[0], size=f[1], draw=f[2])
        wi = umi_fault(base, key, f) if platform == "umi" else camera_imu_fault(base, key, f)
        r.update(indicators(wi, memo))
        err, d = D.solve(wi, mode="vce")
        r.update(err_mm=err, w_final=float(d["w_final"]))
        rows.append(r)
    return rows
