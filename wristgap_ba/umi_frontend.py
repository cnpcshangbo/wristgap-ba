"""Front end of the primary rig: tag detection, finger-tag mask, cross-hand calibration, cube anchors, frame timing."""
import json
import pickle

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp

from . import calibration, features, imu, paths, rig

FINGER_TAGS = {"A": {20, 22, 24}, "B": {21, 23, 24}}


CUBE_MARKER_SIZE_M = 0.070


CUBE_PTS_M = np.array(
    [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]],
    dtype=np.float64,
) * CUBE_MARKER_SIZE_M


def load_exposure_mid_ms(ep, grip):
    """Exposure midpoint of every frame (ms after exposure start), from the camera logs."""
    ep_dir = paths.episode_dir(ep)
    sync = json.loads((ep_dir / "calibration/sync.json").read_text())
    sf0, sf1 = sync["source_frames"]
    imu_key = rig.IMU_KEY[grip]  # left_hand for A, right_hand for B
    dev = sync["imu"][imu_key]["device"]  # mono_1 or mono_2
    rec = ep_dir / "logs/recording"
    synced = pd.read_csv(rec / "synced_frames.csv")
    sub = synced[(synced["stereo_frame"] >= sf0) & (synced["stereo_frame"] <= sf1)].reset_index(drop=True)
    df_c = pd.read_csv(rec / f"{dev}_frames.csv")
    idxs = sub[f"{dev}_frame"].to_numpy()
    dur_ms = (df_c.iloc[idxs]["exposure_end_us"].to_numpy() - df_c.iloc[idxs]["exposure_start_us"].to_numpy()) / 1000.0
    return (0.5 * dur_ms).astype(np.float64)


def shift_nonhold_poses_perframe(p_G, R_G, t_frames, non_hold, tc_ms):
    """Shift non-holdout anchor poses by +tc_ms[k] strictly within contiguous non-holdout segments.
    """
    tc_arr = np.asarray(tc_ms, dtype=np.float64)
    if tc_arr.ndim == 0:
        return imu.shift_nonhold_poses(p_G, R_G, t_frames, non_hold, float(tc_arr))
    if np.max(np.abs(tc_arr)) < 1e-6:
        return p_G.copy(), R_G.copy()
    p_s = p_G.copy()
    R_s = R_G.copy()
    edges = np.diff(np.concatenate([[0], non_hold.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        ts = t_frames[s:e]
        ps = p_G[s:e]
        Rs = R_G[s:e]
        slerp = Slerp(ts, Rot.from_matrix(Rs))
        for k in range(s, e):
            tq = t_frames[k] + tc_arr[k] * 1e-3
            if ts[0] <= tq <= ts[-1]:
                p_s[k] = [np.interp(tq, ts, ps[:, ax]) for ax in range(3)]
                R_s[k] = slerp(tq).as_matrix()
            elif tq > ts[-1]:
                h = ts[-1] - ts[-2]
                alpha = (tq - ts[-1]) / h
                p_s[k] = ps[-1] + alpha * (ps[-1] - ps[-2])
                dR = Rot.from_matrix(Rs[-2].T @ Rs[-1]).as_rotvec()
                R_s[k] = Rs[-1] @ Rot.from_rotvec(alpha * dR).as_matrix()
            else:
                h = ts[1] - ts[0]
                alpha = (ts[0] - tq) / h
                p_s[k] = ps[0] - alpha * (ps[1] - ps[0])
                dR = Rot.from_matrix(Rs[0].T @ Rs[1]).as_rotvec()
                R_s[k] = Rs[0] @ Rot.from_rotvec(-alpha * dR).as_matrix()
    return p_s, R_s


def shift_holdout_readout_perframe(p_full, R_full, t_frames, a, b, tc_ms):
    """Shift estimated camera-time trajectory [a-1 .. b] at t_cam[k] = t_frames[k] + tc_ms[k]*1e-3
    back to exact head-cube timestamps t_frames[a:b].
    """
    tc_arr = np.asarray(tc_ms, dtype=np.float64)
    if tc_arr.ndim == 0:
        return imu.shift_holdout_readout(p_full, R_full, t_frames, a, b, float(tc_arr))
    if np.max(np.abs(tc_arr[a - 1:b + 1])) < 1e-6:
        return p_full[a:b].copy(), R_full[a:b].copy()
    idx = np.arange(a - 1, b + 1)
    t_cam = t_frames[idx] + tc_arr[idx] * 1e-3
    assert np.all(np.diff(t_cam) > 1e-4), "Non-monotonic t_cam!"
    p_seg = p_full[idx]
    R_seg = R_full[idx]
    t_eval = np.clip(t_frames[a:b], t_cam[0], t_cam[-1])
    p_out = np.column_stack([np.interp(t_eval, t_cam, p_seg[:, ax]) for ax in range(3)])
    R_out = Slerp(t_cam, Rot.from_matrix(R_seg))(t_eval).as_matrix()
    return p_out, R_out


def compute_nonunif_stencil(t_cam, dt_nom):
    """Exact normalized second-difference stencil weights (alpha_m, alpha_0, alpha_p) for non-uniform t_cam.
    For uniform t_cam with step dt_nom, returns (+1.0, -2.0, +1.0) identically.
    Satisfies: (alpha_m * c[k-1] + alpha_0 * c[k] + alpha_p * c[k+1]) / dt_nom^2 = exact divided-diff accel!
    """
    n = len(t_cam)
    am = np.ones(n, dtype=np.float64)
    a0 = np.full(n, -2.0, dtype=np.float64)
    ap = np.ones(n, dtype=np.float64)
    dt1 = t_cam[1:-1] - t_cam[:-2]
    dt2 = t_cam[2:] - t_cam[1:-1]
    dt_nom2 = dt_nom * dt_nom
    s = dt1 + dt2
    am[1:-1] = (2.0 * dt_nom2) / (dt1 * s)
    ap[1:-1] = (2.0 * dt_nom2) / (dt2 * s)
    a0[1:-1] = -(am[1:-1] + ap[1:-1])
    return am, a0, ap


def preintegrate_accel_body_triangular_nonunif(t_imu, gyro, acc, t_cam, ti_ms, b_g, R_gi, dt_nom):
    """Exact Forster body-frame triangular-kernel preintegration over arbitrary non-uniform camera times t_cam.
    Matches the non-uniform divided-difference stencil:
      (alpha_m*p[k-1] + alpha_0*p[k] + alpha_p*p[k+1]) / dt_nom^2 = R_G[k] @ (sgn*a_bar - B_bar@b_a) + g_w
   
    """
    tf = t_cam + ti_ms * 1e-3
    n = len(tf)
    idx_f = np.searchsorted(t_imu, tf)
    a_bar_g = np.zeros((n, 3), dtype=np.float64)
    B_bar_g = np.zeros((n, 3, 3), dtype=np.float64)
    clip_flag = np.zeros(n, dtype=bool)

    for k in range(1, n - 1):
        t_prev, t_curr, t_next = tf[k - 1], tf[k], tf[k + 1]
        dt1, dt2_k = t_curr - t_prev, t_next - t_curr
        i0 = max(0, idx_f[k - 1] - 1)
        i1 = min(len(t_imu) - 1, idx_f[k + 1] + 1)
        seg_data = []
        R_cur = np.eye(3)
        R_at_curr = np.eye(3)
        passed_curr = False
        max_a = 0.0
        for i in range(i0, i1):
            ta = max(t_imu[i], t_prev)
            tb = min(t_imu[i + 1], t_next)
            if tb <= ta:
                continue
            sub_segs = [(ta, t_curr), (t_curr, tb)] if (ta < t_curr < tb) else [(ta, tb)]
            dt_seg = max(t_imu[i + 1] - t_imu[i], 1e-9)
            for sa, sb in sub_segs:
                dts = sb - sa
                if dts <= 0:
                    continue
                tm = 0.5 * (sa + sb)
                alpha = (tm - t_imu[i]) / dt_seg
                wm = (1.0 - alpha) * gyro[i] + alpha * gyro[i + 1] - b_g
                am_s = (1.0 - alpha) * acc[i] + alpha * acc[i + 1]
                max_a = max(max_a, float(np.max(np.abs(am_s))))
                R_mid = R_cur @ Rot.from_rotvec(0.5 * wm * dts).as_matrix()
                # Exact non-uniform triangular kernel: integral over [t_prev, t_next] is (dt1 + dt2_k) / 2
                wt = ((tm - t_prev) / dt1 * dts) if tm <= t_curr else ((t_next - tm) / dt2_k * dts)
                seg_data.append((wt, R_mid, am_s))
                R_cur = R_cur @ Rot.from_rotvec(wm * dts).as_matrix()
                if not passed_curr and sb >= t_curr - 1e-12:
                    R_at_curr = R_cur.copy()
                    passed_curr = True
        if not seg_data:
            continue
        R_at_curr_T = R_at_curr.T
        a_int = np.zeros(3)
        B_int = np.zeros((3, 3))
        w_sum = 0.0
        for wt, R_mid, am_s in seg_data:
            dRi = R_at_curr_T @ R_mid
            M = R_gi @ dRi
            a_int += wt * (M @ am_s)
            B_int += wt * M
            w_sum += wt
        if w_sum > 0:
            a_bar_g[k] = a_int / w_sum
            B_bar_g[k] = B_int / w_sum
        if max_a > 38.5:
            clip_flag[k] = True
    am, a0, ap = compute_nonunif_stencil(t_cam, dt_nom)
    return a_bar_g, B_bar_g, dt_nom, clip_flag, am, a0, ap


def compute_flank_noise_and_gravity_nonunif(p_G, R_G, a_bar_g, B_bar_g, clip_flag, sgn, b_a, g_w, t_gi,
                                            dt_nom, non_hold, ws, we, am, a0, ap):
    """compute_flank_noise_and_gravity for frames that are not evenly spaced."""
    idx = np.arange(max(1, ws + 1), min(len(p_G) - 1, we - 1))
    ok = non_hold[idx] & non_hold[idx - 1] & non_hold[idx + 1] & (~clip_flag[idx])
    idx = idx[ok]
    if len(idx) < 20:
        return g_w.copy(), np.nan
    dt2 = dt_nom * dt_nom
    a_gt = (am[idx, None] * p_G[idx - 1] + a0[idx, None] * p_G[idx] + ap[idx, None] * p_G[idx + 1]) / dt2
    ddR = (am[idx, None, None] * R_G[idx - 1] + a0[idx, None, None] * R_G[idx] + ap[idx, None, None] * R_G[idx + 1]) / dt2
    a_pred_nog = (
        sgn * np.einsum("nij,nj->ni", R_G[idx], a_bar_g[idx])
        - np.einsum("nij,njk,k->ni", R_G[idx], B_bar_g[idx], b_a)
        - np.einsum("nij,j->ni", ddR, t_gi)
    )
    res_g = a_gt - a_pred_nog
    g0 = np.median(res_g, axis=0)
    gw_loc = least_squares(lambda g: (res_g - g[None, :]).ravel(), g0, loss="huber", f_scale=0.5).x
    e = res_g - gw_loc[None, :]
    en = np.linalg.norm(e, axis=1)
    inl = en < 3.0
    flank_rms = float(np.sqrt(np.mean(en[inl] ** 2))) if inl.any() else 0.7
    return gw_loc, flank_rms


def bridge_gap(d, meta, tc_ms_arr=None, check_poison=True):
    """Turn a calibration into solver inputs: shifted flank poses, bridged rotations and preintegrated acceleration."""
    Rgi = np.array(meta["Rgi"], dtype=np.float64)
    bg = np.array(meta["bg"], dtype=np.float64)
    gain = np.array(meta["gain"], dtype=np.float64)
    Rgc = np.array(meta["Rgc"], dtype=np.float64)
    tgc = np.array(meta["tgc"], dtype=np.float64)
    tgi = np.array(meta["tgi"], dtype=np.float64)
    ba = np.array(meta["ba"], dtype=np.float64)
    gw = np.array(meta["gw"], dtype=np.float64)
    sgn = float(meta["sgn"])
    ti = float(meta["ti"])

    if tc_ms_arr is None:
        tc_scalar = float(meta["tc"])
        tc_vec = np.full(d.n, tc_scalar, dtype=np.float64)
        use_nonunif = False
    else:
        tc_scalar = float(np.median(tc_ms_arr))
        tc_vec = np.asarray(tc_ms_arr, dtype=np.float64) + float(meta["tc"])
        use_nonunif = True

    if not use_nonunif:
        p_anc, R_anc = imu.shift_nonhold_poses(d.p, d.R, d.t, d.ok, tc_scalar)
    else:
        p_anc, R_anc = shift_nonhold_poses_perframe(d.p, d.R, d.t, d.ok, tc_vec)
    if check_poison:
        assert np.isnan(p_anc[~d.ok]).all() or not np.isnan(d.p[~d.ok]).any()

    gyro_scaled = d.gyro * gain
    t_cam = d.t + tc_vec * 1e-3
    dR_g_or = Rgi @ rig.integrate_gyro_steps(d.u, gyro_scaled, t_cam + ti * 1e-3, bias=bg) @ Rgi.T
    R_G_or = R_anc.copy()
    for a, b in d.windows:
        fwd = [R_anc[a - 1]]
        for k in range(a - 1, b):
            fwd.append(fwd[-1] @ dR_g_or[k])
        end = calibration.so3_log(fwd[-1].T @ R_anc[b])
        R_G_or[a:b] = np.array(fwd[1:-1]) @ calibration.so3_exp(np.arange(1, b - a + 1)[:, None] / (b - a + 1) * end)
    dR_c_or = np.einsum("ji,njk,kl->nil", Rgc, dR_g_or, Rgc)
    R_C_or = np.einsum("nij,jk->nik", R_G_or, Rgc)

    if not use_nonunif:
        tau = tc_scalar + ti
        a_bar_g, B_bar_g, _, clip = imu.preintegrate_accel_body_triangular(
            d.u, gyro_scaled, d.acc, d.t, tau, bg, Rgi
        )
        am = np.ones(d.n, dtype=np.float64)
        a0 = np.full(d.n, -2.0, dtype=np.float64)
        ap = np.ones(d.n, dtype=np.float64)
        dt_steps = np.full(d.n - 1, d.dt, dtype=np.float64)
    else:
        a_bar_g, B_bar_g, _, clip, am, a0, ap = preintegrate_accel_body_triangular_nonunif(
            d.u, gyro_scaled, d.acc, t_cam, ti, bg, Rgi, d.dt
        )
        dt_steps = np.diff(t_cam)

    l_ic = tgc - tgi
    c_known = p_anc + np.einsum("nij,j->ni", R_anc, tgc)
    return dict(
        p_anc=p_anc, R_anc=R_anc, c_known=c_known,
        R_gc=Rgc, t_gc=tgc, R_G_or=R_G_or, dR_g_or=dR_g_or,
        R_C_or=R_C_or, dR_c_or=dR_c_or,
        a_bar_g=a_bar_g, B_bar_g=B_bar_g, clip=clip,
        am=am, a0=a0, ap=ap, dt_steps=dt_steps, t_cam=t_cam,
        tc_vec=tc_vec, use_nonunif=use_nonunif,
        sgn=sgn, b_a=ba, g_w=gw, t_gi=tgi, l_ic=l_ic,
        tc=tc_scalar, ti=ti, tau=tc_scalar + ti,
        R_gi=Rgi, b_g=bg, gain=gain, c_meta=meta,
    )


def load_calib_scaled(grip, scale=1.0):
    """Return (K_scaled, D) for resolution (640*scale, 400*scale). scale=3.0 is native 1920x1200."""
    K640, D = rig.load_calib_640(grip)
    K = K640.copy()
    K[:2, :] *= float(scale)
    return K, D


def load_video(ep, grip, video_mode="640"):
    """Grayscale frames and their scale (width / 640).
    640: video of the main dataset. 640_sharp: full-resolution sample video, downscaled. 1920: the same at full size."""
    if video_mode == "640":
        cfg = rig.EP_CFG[ep]
        return rig.load_video_gray(grip, cfg["off"], cfg["n"]), 1.0
    scale = {"640_sharp": 1.0, "1920": 3.0}[video_mode]
    vid = paths.episode_dir(ep) / f"videos/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
    cap = cv2.VideoCapture(str(vid))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if scale != 3.0:
            gray = cv2.resize(gray, (640, 400), interpolation=cv2.INTER_AREA)
        frames.append(gray)
    cap.release()
    if not frames:
        raise FileNotFoundError(vid)
    return frames, scale


def match_pairs(d, video, mask_x):
    """Same as rig.match_pairs_crop, with an arbitrary cut column."""
    if mask_x == rig.MASK_X[d.g]:
        return rig.match_pairs_crop(d, video)
    h, w = video[0].shape
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:, :min(w, int(round(mask_x)))] = 255
    sift = cv2.SIFT_create(nfeatures=1200)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    cache = {}

    def feat(i):
        assert d.ok[i]
        if i not in cache:
            kp, f = sift.detectAndCompute(video[i], mask)
            if f is None or len(kp) == 0:
                cache[i] = (np.zeros((0, 3)), None)
            else:
                cache[i] = (rig.undistort_kb_rays(np.array([k.pt for k in kp]).reshape(-1, 2), d.K, d.D), f)
        return cache[i]

    pairs = []
    offset = 4 if d.ep == "ep1" else 2
    starts = sorted(set(range(0, d.n - 12, 15)) | set(range(2, d.n - 12, offset)))
    for i in starts:
        j = i + 10
        if not d.ok[i:j + 1].all() or np.linalg.norm(d.p[j] - d.p[i]) < 0.03:
            continue
        r, f = feat(i)
        s, h_desc = feat(j)
        if f is None or h_desc is None or min(len(r), len(s)) < 30:
            continue
        good = [(m.queryIdx, m.trainIdx) for m, b in bf.knnMatch(f, h_desc, k=2) if m.distance < 0.72 * b.distance]
        if len(good) < 25:
            continue
        x, y = np.array(good).T
        a, b = r[x], s[y]
        z = (a[:, 2] > 0.25) & (b[:, 2] > 0.25)
        if z.sum() < 25:
            continue
        a, b = a[z], b[z]
        q, v = a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:]
        try:
            E, m = cv2.findEssentialMat(q, v, np.eye(3), cv2.RANSAC, 0.999, 0.003)
            if E is None or m is None or m.sum() < 20:
                continue
            nn, r21, _, _ = cv2.recoverPose(E, q, v, np.eye(3), mask=m)
        except cv2.error:
            continue
        if nn < 20:
            continue
        pairs.append((i, j, a[m.ravel() > 0], b[m.ravel() > 0], r21.T))
    return pairs


def build_tracks(frames, ws, we, K, D, mask_x, R_C_prior, dR_cam_gyro):
    """KLT and SIFT tracks in frames [ws, we), left of the cut column mask_x."""
    return features.build_tracks_crop(frames, ws, we, K, D, int(round(mask_x)), R_C_prior, gyro_klt_fixed=True, dR_cam_gyro=dR_cam_gyro)


def load_cube_models():
    return json.loads((paths.episode_dir("ep1") / "calibration/cube_models.json").read_text())


def scan_tags(ep, grip):
    """Detect the ArUco tags of an episode in the 1920 px video. Uses images only, never poses. Cached on disk.

    opp_cube: {frame: [(tag id, corners in px), ...]} for the cube on the other gripper.
    own_finger_xmins_640: left edges (at 640 px width) of the tags on the gripper's own fingers."""
    cache = paths.CACHE / "umi" / f"tags_{ep}_{grip}.pkl"
    if cache.exists():
        return pickle.load(cache.open("rb"))
    opp_ids = {int(k) for k in load_cube_models()["gripper_B" if grip == "A" else "gripper_A"]}
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    frames, scale = load_video(ep, grip, "1920")
    opp_cube, own = {}, []
    for fi, gray in enumerate(frames):
        corners, ids, _ = det.detectMarkers(gray)
        if ids is None:
            continue
        cube, edges = [], []
        for c, mid in zip(corners, ids.flatten()):
            pts = c[0].astype(np.float64); x = pts[:, 0] / scale
            if int(mid) in opp_ids:
                cube.append((int(mid), pts))
            elif int(mid) in FINGER_TAGS[grip] and float(x.mean()) > 380.0:
                edges.append(float(x.min()))
        own += sorted(edges, reverse=True)[:2]      # further tags belong to the other gripper
        if cube:
            opp_cube[fi] = cube
    out = dict(scale=scale, opp_cube=opp_cube, own_finger_xmins_640=own)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(out, f, protocol=5)
    return out


def finger_tag_cut(aruco_data, grip, margin_640=20.0):
    """Finger-tag mask: 10th percentile of the tags' left edges minus a margin, limited to [300, 520].
    With fewer than five detections the fixed crop is kept."""
    xs = aruco_data["own_finger_xmins_640"]
    if len(xs) < 5:
        return int(rig.MASK_X[grip]), dict(n_det=len(xs), fallback=True)
    arr = np.asarray(xs, dtype=np.float64)
    p10 = float(np.percentile(arr, 10))
    p50 = float(np.percentile(arr, 50))
    mx = int(np.clip(round(p10 - margin_640), 300, 520))
    return mx, dict(n_det=len(xs), p10=round(p10, 2), p50=round(p50, 2), margin=margin_640, mask_x=mx, fallback=False)


def solve_known_rot_4corner_pnp(uv_obs, pts_w, R_wc, K_vid, D_vid, scale_vid):
    """Closed-form, ambiguity-free known-rotation linear PnP from 4 cube-face corners.
    Returns (c_est, reproj_err_640_px, depth_m).
    """
    rays = rig.undistort_kb_rays(uv_obs, K_vid, D_vid)
    dirs_w = (R_wc @ rays.T).T
    A_m = np.zeros((3, 3), dtype=np.float64)
    b_m = np.zeros(3, dtype=np.float64)
    for pw, dw in zip(pts_w, dirs_w):
        P_orth = np.eye(3) - np.outer(dw, dw)
        A_m += P_orth
        b_m += P_orth @ pw
    try:
        c_est = np.linalg.solve(A_m, b_m)
    except np.linalg.LinAlgError:
        return None, np.inf, np.inf
    pts_c = (R_wc.T @ (pts_w - c_est).T).T
    if np.any(pts_c[:, 2] < 0.05):
        return None, np.inf, np.inf
    uv_pred = rig.project_kb(pts_c, K_vid, D_vid)
    err_640 = float(np.mean(np.linalg.norm(uv_pred - uv_obs, axis=1))) / scale_vid
    depth_m = float(np.mean(pts_c[:, 2]))
    return c_est, err_640, depth_m


def estimate_cross_cube_tgc_offset(aruco_data, d_self, bdict_self, p_opp_at_self_tcam, R_opp_at_self_tcam,
                                   ok_opp, grip, K_vid, D_vid):
    """Offset of the hand-eye translation from frames outside the gaps (t_gc_cc - t_gc_used) via known-rotation cross-cube PnP.
    Uses ONLY frames where BOTH d_self.ok[fi] and ok_opp[fi] are True.
    Returns (t_gc_cc_delta, diag_dict). If < 5 valid observations, returns (zeros(3), diag).
    """
    cube_models = load_cube_models()
    opp_key = "gripper_B" if grip == "A" else "gripper_A"
    scale_vid = aruco_data["scale"]
    deltas = []
    reprojs = []
    for fi, dets in sorted(aruco_data["opp_cube"].items()):
        if not (d_self.ok[fi] and ok_opp[fi]):
            continue
        if not (np.all(np.isfinite(bdict_self["p_anc"][fi])) and np.all(np.isfinite(p_opp_at_self_tcam[fi]))):
            continue
        R_g_self = bdict_self["R_anc"][fi]
        R_wc = R_g_self @ bdict_self["R_gc"]
        c_used = bdict_self["c_known"][fi]
        R_opp = R_opp_at_self_tcam[fi]
        t_opp = p_opp_at_self_tcam[fi]
        for mid, uv_obs in dets:
            T_gm = np.array(cube_models[opp_key][str(mid)], dtype=np.float64)
            pts_g = (T_gm[:3, :3] @ CUBE_PTS_M.T).T + T_gm[:3, 3]
            pts_w = (R_opp @ pts_g.T).T + t_opp
            c_est, err640, depth_m = solve_known_rot_4corner_pnp(uv_obs, pts_w, R_wc, K_vid, D_vid, scale_vid)
            if c_est is not None and err640 < 8.0 and 0.08 < depth_m < 0.70:
                # delta in self-gripper frame: c_est = p_g + R_g @ t_gc_true => c_est - c_used = R_g @ (t_gc_true - t_gc_used)
                d_g = R_g_self.T @ (c_est - c_used)
                if np.linalg.norm(d_g) < 0.05:
                    deltas.append(d_g)
                    reprojs.append(err640)
    if len(deltas) < 5:
        return np.zeros(3, dtype=np.float64), dict(n_obs=len(deltas), used=False)
    arr = np.array(deltas)
    med = np.median(arr, axis=0)
    mad_mm = float(np.median(np.linalg.norm(arr - med, axis=1)) * 1000.0)
    return med, dict(
        n_obs=len(deltas), used=True,
        delta_tgc_mm=np.round(med * 1000.0, 2).tolist(),
        mad_mm=round(mad_mm, 2),
        med_reproj_640_px=round(float(np.median(reprojs)), 2),
    )


def build_cross_cube_anchors_for_window(
    aruco_data, grip, a, b_end, R_C_prior, R_gc, t_gc_cc_delta,
    p_opp_at_self_tcam, R_opp_at_self_tcam, valid_opp_mask,
    K_vid, D_vid, sigma_cc_m=0.015, max_reproj_640=5.0, max_depth_m=0.65,
):
    """Build per-frame 3D camera-position anchors inside [a, b_end) from cross-gripper cube PnP.
    Returns dict: fi -> (c_anchor_in_c_used_frame, sigma_m, reproj_640_px, depth_m).
    Note: valid_opp_mask[fi] determines whether opposite gripper pose is available at frame fi.
    """
    cube_models = load_cube_models()
    opp_key = "gripper_B" if grip == "A" else "gripper_A"
    scale_vid = aruco_data["scale"]
    anchors = {}
    for fi in range(a, b_end):
        if fi not in aruco_data["opp_cube"] or not valid_opp_mask[fi]:
            continue
        if not (np.all(np.isfinite(p_opp_at_self_tcam[fi])) and np.all(np.isfinite(R_opp_at_self_tcam[fi]))):
            continue
        R_wc = R_C_prior[fi]
        R_g_self = R_wc @ R_gc.T
        R_opp = R_opp_at_self_tcam[fi]
        t_opp = p_opp_at_self_tcam[fi]
        c_list = []
        e_list = []
        d_list = []
        for mid, uv_obs in aruco_data["opp_cube"][fi]:
            T_gm = np.array(cube_models[opp_key][str(mid)], dtype=np.float64)
            pts_g = (T_gm[:3, :3] @ CUBE_PTS_M.T).T + T_gm[:3, 3]
            pts_w = (R_opp @ pts_g.T).T + t_opp
            c_est, err640, depth_m = solve_known_rot_4corner_pnp(uv_obs, pts_w, R_wc, K_vid, D_vid, scale_vid)
            if c_est is not None and err640 < max_reproj_640 and 0.08 < depth_m < max_depth_m:
                # Shift back from true physical camera center to c_used (= p_G + R_G @ t_gc_used) frame
                c_in_used = c_est - R_g_self @ t_gc_cc_delta
                c_list.append(c_in_used)
                e_list.append(err640)
                d_list.append(depth_m)
        if c_list:
            # If multiple faces seen, pick lowest-reprojection (or average)
            best_i = int(np.argmin(e_list))
            # Scale sigma mildly with depth & reprojection quality
            sig = float(sigma_cc_m) * max(1.0, d_list[best_i] / 0.25) * max(1.0, e_list[best_i] / 2.0)
            anchors[fi] = (c_list[best_i], sig, e_list[best_i], d_list[best_i])
    return anchors


def interp_opp_trajectory_to_tcam(p_opp, R_opp, t_opp, t_cam_self, valid_opp):
    """Interpolate opposite gripper trajectory (defined at t_opp) onto self camera timestamps t_cam_self.
    Strictly operates within contiguous valid_opp segments (zero leakage across invalid/NaN frames).
    """
    n = len(t_cam_self)
    p_out = np.full((n, 3), np.nan, dtype=np.float64)
    R_out = np.full((n, 3, 3), np.nan, dtype=np.float64)
    ok_out = np.zeros(n, dtype=bool)
    edges = np.diff(np.concatenate([[0], valid_opp.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        ts = t_opp[s:e]
        ps = p_opp[s:e]
        Rs = R_opp[s:e]
        slerp = Slerp(ts, Rot.from_matrix(Rs))
        for k in range(s, e):
            tq = t_cam_self[k]
            if ts[0] <= tq <= ts[-1]:
                p_out[k] = [np.interp(tq, ts, ps[:, ax]) for ax in range(3)]
                R_out[k] = slerp(tq).as_matrix()
                ok_out[k] = True
            elif tq > ts[-1] and (tq - ts[-1]) < 0.025:
                h = ts[-1] - ts[-2]
                alpha = (tq - ts[-1]) / h
                p_out[k] = ps[-1] + alpha * (ps[-1] - ps[-2])
                dR = Rot.from_matrix(Rs[-2].T @ Rs[-1]).as_rotvec()
                R_out[k] = Rs[-1] @ Rot.from_rotvec(alpha * dR).as_matrix()
                ok_out[k] = True
            elif tq < ts[0] and (ts[0] - tq) < 0.025:
                h = ts[1] - ts[0]
                alpha = (ts[0] - tq) / h
                p_out[k] = ps[0] - alpha * (ps[1] - ps[0])
                dR = Rot.from_matrix(Rs[0].T @ Rs[1]).as_rotvec()
                R_out[k] = Rs[0] @ Rot.from_rotvec(-alpha * dR).as_matrix()
                ok_out[k] = True
    return p_out, R_out, ok_out
