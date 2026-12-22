"""Front end for datasets rectified to a pinhole camera (TRUMI, EuRoC, TUM-VI). The reference pose is the camera."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from . import features, imu


def make_hold_mask(n: int, hold_windows):
    hold = np.zeros(n, dtype=bool)
    for a, b in hold_windows:
        hold[a:b] = True
    return hold


def build_pinhole_tracks_uv(frames, valid_mask, win_start, win_end, K, R_C_prior, dR_cam_gyro):
    """KLT tracks predicted with the gyroscope, plus SIFT tracks that link revisited views."""
    H, W = valid_mask.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def uv_to_rays(pts):
        xn = (pts[:, 0] - cx) / fx
        yn = (pts[:, 1] - cy) / fy
        rays = np.column_stack([xn, yn, np.ones(len(pts), dtype=np.float64)])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays

    def rays_to_uv(rays):
        u = fx * (rays[:, 0] / rays[:, 2]) + cx
        v = fy * (rays[:, 1] / rays[:, 2]) + cy
        return np.column_stack([u, v])

    klt_params = dict(
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    klt_init = dict(**klt_params, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    active, finished, next_tid = {}, [], 0

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32)
            rays0 = uv_to_rays(p0.astype(np.float64))
            rays1_pred = rays0 @ dR_cam_gyro[fi - 1]
            ok_p = rays1_pred[:, 2] > 0.10
            p1_init = p0.copy()
            if ok_p.any():
                p1_init[ok_p] = rays_to_uv(rays1_pred[ok_p]).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                frames[fi - 1], im, p0.reshape(-1, 1, 2), p1_init.reshape(-1, 1, 2), **klt_init
            )
            p1_2d = p1.reshape(-1, 2)
            rays1 = uv_to_rays(p1_2d.astype(np.float64))
            rays0_pred = rays1 @ dR_cam_gyro[fi - 1].T
            ok_b = rays0_pred[:, 2] > 0.10
            p0_init = p1_2d.copy()
            if ok_b.any():
                p0_init[ok_b] = rays_to_uv(rays0_pred[ok_b]).astype(np.float32)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(
                im, frames[fi - 1], p1, p0_init.reshape(-1, 1, 2), **klt_init
            )
            fb = np.linalg.norm(p0 - p0r.reshape(-1, 2), axis=1)
            new_active = {}
            for tid, pt, s1, s2, e_fb in zip(tids, p1_2d, st1.ravel(), st2.ravel(), fb):
                u, v = float(pt[0]), float(pt[1])
                ui, vi = int(round(u)), int(round(v))
                in_m = (4 <= ui < W - 4) and (4 <= vi < H - 4) and (valid_mask[vi, ui] > 0)
                if s1 == 1 and s2 == 1 and e_fb < 0.7 and in_m:
                    active[tid].append((fi, u, v))
                    new_active[tid] = active[tid]
                else:
                    if len(active[tid]) >= 5:
                        finished.append(active[tid])
            active = new_active

        if (fi - win_start) % 4 == 0 or len(active) < 120:
            m = valid_mask.copy()
            for tr in active.values():
                u, v = tr[-1][1:]
                cv2.circle(m, (int(round(u)), int(round(v))), 10, 0, -1)
            need = 280 - len(active)
            if need > 10:
                cs = cv2.goodFeaturesToTrack(
                    im, maxCorners=need, qualityLevel=0.01, minDistance=10, mask=m, blockSize=5
                )
                if cs is not None:
                    for u, v in cs.reshape(-1, 2):
                        active[next_tid] = [(fi, float(u), float(v))]
                        next_tid += 1

    for tr in active.values():
        if len(tr) >= 5:
            finished.append(tr)

    tracks = []
    for tr in finished:
        sub = tr[::2] if len(tr) > 12 else tr
        if len(tr) > 12 and sub[-1][0] != tr[-1][0]:
            sub.append(tr[-1])
        pts = np.array([[u, v] for _, u, v in sub], dtype=np.float64)
        rays = uv_to_rays(pts)
        ok = rays[:, 2] > 0.28
        if ok.sum() < 4:
            continue
        obs = [
            (sub[i][0], rays[i, 0] / rays[i, 2], rays[i, 1] / rays[i, 2], rays[i], pts[i, 0], pts[i, 1])
            for i in range(len(sub)) if ok[i]
        ]
        tracks.append(obs)

    # SIFT tracks that link revisited views
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, 5))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], valid_mask)
        if desc is not None and len(kps) >= 20:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = uv_to_rays(pts)
            feats[fi] = (pts, rays, desc)

    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    kfv = [fi for fi in kf_idx if fi in feats]
    nk = len(kfv)
    R_kf = np.array([R_C_prior[fi] for fi in kfv])
    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
        cands = {i + s for s in (1, 2, 4, 8) if i + s < nk}
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 10:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 10).astype(int)]
        cands.update(rev)
        f1 = kfv[i]
        _, r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]
            _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [
                m for m, nn in ms
                if m.distance < 0.72 * nn.distance and r1[m.queryIdx, 2] > 0.28 and r2[m.trainIdx, 2] > 0.28
            ]
            if len(good) < 12:
                continue
            p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
            p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.005)
            except cv2.error:
                continue
            if E is None or inl is None or int(inl.sum()) < 12:
                continue
            for m, ok_m in zip(good, inl.ravel().astype(bool)):
                if ok_m:
                    union((f1, m.queryIdx), (f2, m.trainIdx))

    sift_groups = {}
    for node in list(parent.keys()):
        sift_groups.setdefault(find(node), []).append(node)
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 3:
            continue
        obs = []
        for fi, ki in sorted(by_f.items()):
            pt = feats[fi][0][ki]
            ray = feats[fi][1][ki]
            obs.append((fi, ray[0] / ray[2], ray[1] / ray[2], ray, pt[0], pt[1]))
        tracks.append(obs)
    return tracks


def init_cpu_pnp_smooth_pinhole(tracks, a, b_end, is_anchor, c_known, R_C_prior, K):
    """Pinhole version of features.init_cpu_pnp_smooth."""
    L = b_end - a
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    c_start, c_end = c_known[a - 1], c_known[b_end]
    c_lin = np.array([(1.0 - (i + 1) / (L + 1)) * c_start + ((i + 1) / (L + 1)) * c_end for i in range(L)])

    anc_pts_by_f = {fi: [] for fi in range(a, b_end)}
    for tr in tracks:
        anc_obs = [o for o in tr if is_anchor[o[0]]]
        if len(anc_obs) < 2:
            continue
        cs = np.array([c_known[o[0]] for o in anc_obs])
        ds = np.array([R_C_prior[o[0]] @ o[3] for o in anc_obs])
        if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 3.0:
            continue
        X = features.triangulate_track_vec(cs, ds)
        if X is None or not np.all(np.isfinite(X)):
            continue
        ok_cnt = 0
        for o in anc_obs:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            if np.linalg.norm(Xc) < 0.14 or np.linalg.norm(Xc) > 7.5 or Xc[2] < 0.05:
                continue
            u = fx * (Xc[0] / Xc[2]) + cx
            v = fy * (Xc[1] / Xc[2]) + cy
            if np.hypot(u - o[4], v - o[5]) < 3.0:
                ok_cnt += 1
        if ok_cnt < 2:
            continue
        for o in tr:
            if a <= o[0] < b_end:
                anc_pts_by_f[o[0]].append((o[4], o[5], o[3], X))

    rng = np.random.default_rng(0)
    init_obs_c = np.zeros((L, 3))
    init_obs_w = np.zeros(L)
    for i in range(L):
        fi = a + i
        plist = anc_pts_by_f[fi]
        if len(plist) < 5:
            continue
        uv_arr = np.array([[p[0], p[1]] for p in plist])
        rays_arr = np.array([p[2] for p in plist])
        X_arr = np.array([p[3] for p in plist])
        Rc = R_C_prior[fi]
        dirs_w = (Rc @ rays_arr.T).T
        I = np.eye(3)
        Ps = I[None, :, :] - dirs_w[:, :, None] * dirs_w[:, None, :]
        bs = np.einsum("nij,nj->ni", Ps, X_arr)
        best_cnt, best_c = 0, None
        m = len(plist)
        for _ in range(min(120, m * (m - 1) // 2)):
            p_i, p_j = rng.choice(m, size=2, replace=False)
            A = Ps[p_i] + Ps[p_j]
            if np.linalg.cond(A) > 1e5:
                continue
            cc = np.linalg.solve(A, bs[p_i] + bs[p_j])
            Xc = (X_arr - cc[None, :]) @ Rc
            vz = Xc[:, 2] > 0.05
            if vz.sum() <= best_cnt:
                continue
            up = fx * (Xc[vz, 0] / Xc[vz, 2]) + cx
            vp = fy * (Xc[vz, 1] / Xc[vz, 2]) + cy
            err = np.hypot(up - uv_arr[vz, 0], vp - uv_arr[vz, 1])
            cnt = int((err < 4.5).sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_c = cc
        if best_c is not None and best_cnt >= 5:
            Xc = (X_arr - best_c[None, :]) @ Rc
            vz = Xc[:, 2] > 0.05
            if vz.sum() >= 5:
                up = fx * (Xc[vz, 0] / Xc[vz, 2]) + cx
                vp = fy * (Xc[vz, 1] / Xc[vz, 2]) + cy
                inl = np.zeros(m, dtype=bool)
                inl[vz] = np.hypot(up - uv_arr[vz, 0], vp - uv_arr[vz, 1]) < 4.5
                if inl.sum() >= 5:
                    cc = np.linalg.solve(Ps[inl].sum(axis=0) + 1e-6 * I, bs[inl].sum(axis=0))
                    if np.linalg.norm(cc - c_lin[i]) < 1.0:
                        init_obs_c[i] = cc
                        init_obs_w[i] = min(float(inl.sum()) / 15.0, 4.0)

    # Smooth quadratic interpolation anchoring endpoints + PnP observations
    # Minimize sum_i w_obs[i] ||c_i - obs_i||^2 + w_s * sum ||c_{i+1} - c_i||^2 + w_a * sum ||c_{i-1}-2c_i+c_{i+1}||^2
    H_mat = np.zeros((L, L), dtype=np.float64)
    rhs = np.zeros((L, 3), dtype=np.float64)
    w_v = 2.0
    w_a = 15.0
    for i in range(L):
        if init_obs_w[i] > 0:
            H_mat[i, i] += init_obs_w[i]
            rhs[i] += init_obs_w[i] * init_obs_c[i]
    for i in range(-1, L):
        if 0 <= i < L and 0 <= i + 1 < L:
            H_mat[i, i] += w_v; H_mat[i + 1, i + 1] += w_v
            H_mat[i, i + 1] -= w_v; H_mat[i + 1, i] -= w_v
        elif i == -1:
            H_mat[0, 0] += w_v; rhs[0] += w_v * c_start
        elif i == L - 1:
            H_mat[L - 1, L - 1] += w_v; rhs[L - 1] += w_v * c_end
    for i in range(L):
        coeffs = [(i - 1, 1.0), (i, -2.0), (i + 1, 1.0)]
        b_fix = np.zeros(3)
        free_c = []
        for idx_c, val in coeffs:
            if idx_c == -1:
                b_fix += val * c_start
            elif idx_c == L:
                b_fix += val * c_end
            else:
                free_c.append((idx_c, val))
        for i1, v1 in free_c:
            rhs[i1] -= w_a * v1 * b_fix
            for i2, v2 in free_c:
                H_mat[i1, i2] += w_a * v1 * v2
    c_init = np.linalg.solve(H_mat + 1e-6 * np.eye(L), rhs)
    return c_init, int((init_obs_w > 0).sum())


def fit_accel_lever_model_multiscale(p_in, R_in, a_bar, B_bar, dt, non_hold, clip, H: int = 15):
    """Calibrate (sgn=+1, b_a, g_w, t_gi) strictly on non-holdout frames using the exact
    H-step (T = H*dt = 0.5 s) discrete triangular double-integral identity.
    The long step suppresses frame-to-frame jitter of the reference poses.
    """
    n = len(p_in)
    T = H * dt
    wts = np.concatenate([np.arange(1, H + 1), np.arange(H - 1, 0, -1)]).astype(np.float64)
    wts /= wts.sum()
    step = max(1, H // 3)
    A_rows, y_rows = [], []
    for k in range(H + 1, n - H - 1, step):
        if not non_hold[k - H:k + H + 1].all():
            continue
        if clip[k - H + 1:k + H].any():
            continue
        a_gt = (p_in[k + H] - 2.0 * p_in[k] + p_in[k - H]) / (T * T)
        ddR = (R_in[k + H] - 2.0 * R_in[k] + R_in[k - H]) / (T * T)
        Rs = R_in[k - H + 1:k + H]
        a_im = np.sum(np.einsum("nij,nj->ni", Rs, a_bar[k - H + 1:k + H]) * wts[:, None], axis=0)
        B_im = np.sum(np.einsum("nij,njk->nik", Rs, B_bar[k - H + 1:k + H]) * wts[:, None, None], axis=0)
        Ak = np.zeros((3, 9), dtype=np.float64)
        Ak[:, 0:3] = -B_im
        Ak[:, 3:6] = np.eye(3)
        Ak[:, 6:9] = -ddR
        A_rows.append(Ak)
        y_rows.append(a_gt - a_im)
    A = np.vstack(A_rows)
    y = np.concatenate(y_rows)
    # Weak L2 prior on lever arm (sigma = 0.08 m) to prevent overfitting on low-rotation sequences
    def res_fn(x):
        r_data = A @ x - y
        r_reg = x[6:9] / 0.08
        return np.concatenate([r_data, r_reg])
    sol = least_squares(res_fn, np.zeros(9), loss="huber", f_scale=0.3).x
    r = np.linalg.norm((A @ sol - y).reshape(-1, 3), axis=1)
    return 1.0, sol[:3], sol[3:6], sol[6:9], float(np.median(r))


def compute_flank_noise_and_gravity_multiscale(
    p_in, R_in, a_bar, B_bar, clip, sgn, b_a, g_w, t_gi, dt, non_hold, ws, we, H: int = 10
):
    """Estimate local non-holdout flank gravity g_w_loc and flank accel RMS at T = H*dt (0.33s)
    strictly inside non-holdout flanks [ws, we).
    """
    n = len(p_in)
    T = H * dt
    wts = np.concatenate([np.arange(1, H + 1), np.arange(H - 1, 0, -1)]).astype(np.float64)
    wts /= wts.sum()
    res_g_list = []
    for k in range(max(H + 1, ws + H), min(n - H - 1, we - H)):
        if not non_hold[k - H:k + H + 1].all():
            continue
        if clip[k - H + 1:k + H].any():
            continue
        a_gt = (p_in[k + H] - 2.0 * p_in[k] + p_in[k - H]) / (T * T)
        ddR = (R_in[k + H] - 2.0 * R_in[k] + R_in[k - H]) / (T * T)
        Rs = R_in[k - H + 1:k + H]
        a_im = np.sum(np.einsum("nij,nj->ni", Rs, a_bar[k - H + 1:k + H]) * wts[:, None], axis=0)
        B_im = np.sum(np.einsum("nij,njk->nik", Rs, B_bar[k - H + 1:k + H]) * wts[:, None, None], axis=0)
        a_pred_nog = sgn * a_im - B_im @ b_a - ddR @ t_gi
        res_g_list.append(a_gt - a_pred_nog)
    if len(res_g_list) < 10:
        return g_w.copy(), 0.7
    res_g = np.asarray(res_g_list, dtype=np.float64)
    g0 = np.median(res_g, axis=0)
    gw_loc = least_squares(lambda g: (res_g - g[None, :]).ravel(), g0, loss="huber", f_scale=0.3).x
    en = np.linalg.norm(res_g - gw_loc[None, :], axis=1)
    inl = en < 2.0
    # Use a conservative floor of 0.4 m/s^2 so Stage 0-1 safe w_init stays in [1000, 4500]
    flank_rms = float(max(np.sqrt(np.mean(en[inl] ** 2)) if inl.any() else 0.7, 0.4))
    return gw_loc, flank_rms


def prepare_sequence_inputs(io, seq_name: str, hold_windows, s_map: float, poison: bool = True, flank_pad: int = 120):
    """Calibration, tracks and initial positions for all gaps of a sequence. `io` provides the data and io.K_RECT."""
    meta = io.load_sequence_meta(seq_name)
    frames, valid_mask = io.load_or_build_rect_frames(seq_name)
    n = meta["n"]
    hold = make_hold_mask(n, hold_windows)
    non_hold = (~hold) & meta["valid_pose"]

    # Reference poses in true SI meters (inside the gap they are only used for scoring, after the solve)
    p_ref = meta["p_slam"] * s_map
    R_ref = meta["R_slam"].copy()

    p_in = p_ref.copy()
    R_in = R_ref.copy()
    if poison:
        p_in[hold] = np.nan
        R_in[hold] = np.nan

    # 1. Gyroscope calibration outside the gaps, then bridging of the rotation
    R_C_or, dR_c_or, td_g, R_ci, b_g, med_g = imu.fit_gyro_bridge(
        R_in, meta["t_imu"], meta["gyro"], meta["t_frames"], non_hold, hold_windows
    )
    # 2. Exact Forster triangular-kernel IMU preintegration (IMU-only, zero pose access)
    a_bar, B_bar, dt, clip = imu.preintegrate_accel_body_triangular(
        meta["t_imu"], meta["gyro"], meta["acc"], meta["t_frames"], td_g, b_g, R_ci
    )
    # 3. Strictly non-holdout accelerometer + lever-arm calibration (H=15, T=0.5s)
    # Note: since p_in IS the camera center (R_gc=I, t_gc=0), l_ic = -t_gi
    sgn, b_a, g_w, t_gi, accres = fit_accel_lever_model_multiscale(
        p_in, R_in, a_bar, B_bar, dt, non_hold, clip, H=15
    )
    R_gc = np.eye(3, dtype=np.float64)
    l_ic = -t_gi

    win_data = []
    for wi, (a, b) in enumerate(hold_windows):
        ws = max(0, a - flank_pad)
        we = min(n, b + flank_pad)
        tracks = build_pinhole_tracks_uv(
            frames, valid_mask, ws, we, io.K_RECT, R_C_or, dR_c_or
        )
        gw_loc, flank_rms = compute_flank_noise_and_gravity_multiscale(
            p_in, R_in, a_bar, B_bar, clip, sgn, b_a, g_w, t_gi, dt, non_hold, ws, we, H=10
        )
        c_init, n_pnp = init_cpu_pnp_smooth_pinhole(
            tracks, a, b, non_hold, p_in, R_C_or, io.K_RECT
        )
        # Pre-solve observable gyro-bridge endpoint closure (no reference inside the gap)
        Rf = R_in[a - 1].copy()
        for k in range(a - 1, b):
            Rf = Rf @ dR_c_or[k]
        d_end_deg = float(np.degrees(np.linalg.norm(Rot.from_matrix(Rf.T @ R_in[b]).as_rotvec())))

        win_data.append(dict(
            seq=seq_name,
            win_idx=wi,
            a=a, b=b, ws=ws, we=we,
            tracks=tracks,
            gw_loc=gw_loc,
            flank_rms=float(flank_rms),
            c_init=c_init,
            n_pnp=n_pnp,
            d_end_deg=d_end_deg,
        ))

    seq_calib = dict(
        seq=seq_name,
        n=n, dt=float(dt), s_map=float(s_map),
        td_g=float(td_g), R_ci=R_ci, b_g=b_g, med_g=float(med_g),
        sgn=float(sgn), b_a=b_a, g_w=g_w, t_gi=t_gi, l_ic=l_ic,
        R_gc=R_gc, accres=float(accres), n_clip=int(clip.sum()),
        non_hold=non_hold, c_known=p_in, R_C_or=R_C_or, dR_c_or=dR_c_or,
        a_bar=a_bar, B_bar=B_bar,
        # Reference arrays kept strictly separate for evaluation only
        p_ref=p_ref, R_ref=R_ref,
    )
    return seq_calib, win_data
