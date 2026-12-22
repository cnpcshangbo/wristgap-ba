"""IMU preintegration, flank statistics and time shifts of reference poses."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp

from . import rig


def compute_flank_noise_and_gravity(p_anc, R_anc, a_bar_g, B_bar_g, clip, sgn, b_a, g_w, t_gi, dt, non_hold, ws, we):
    """Estimate local non-holdout flank gravity g_w_loc and trimmed flank accel RMS strictly on non-holdout flanks."""
    n = len(p_anc)
    gw_loc = fit_local_flank_gravity(p_anc, R_anc, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip, ws, we)
    if gw_loc is None:
        gw_loc = g_w.copy()
    idx = np.arange(max(1, ws + 1), min(n - 1, we - 1))
    ok = non_hold[idx] & non_hold[idx - 1] & non_hold[idx + 1] & (~clip[idx])
    idx = idx[ok]
    if len(idx) < 10:
        return gw_loc, 0.7
    dt2 = dt * dt
    a_gt = (p_anc[idx + 1] - 2.0 * p_anc[idx] + p_anc[idx - 1]) / dt2
    ddR = (R_anc[idx + 1] - 2.0 * R_anc[idx] + R_anc[idx - 1]) / dt2
    a_pred = (
        sgn * np.einsum("nij,nj->ni", R_anc[idx], a_bar_g[idx])
        - np.einsum("nij,njk,k->ni", R_anc[idx], B_bar_g[idx], b_a)
        + gw_loc[None, :]
        - np.einsum("nij,j->ni", ddR, t_gi)
    )
    en = np.linalg.norm(a_gt - a_pred, axis=1)
    inl = en < 3.0
    flank_rms = float(np.sqrt(np.mean(en[inl] ** 2))) if inl.any() else 0.7
    return gw_loc, flank_rms


def skew_mat(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def fit_gyro_bridge(R_G, t_imu, gyro, t_frames, non_hold, hold_windows):
    """Fit time offset, gyroscope alignment and bias outside the gaps. Returns bridged rotations and per-frame steps."""
    R_est, td, R_gi, bias, med = rig.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, hold_windows)
    dR_i = rig.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=bias)
    return R_est, np.einsum("ij,njk,lk->nil", R_gi, dR_i, R_gi), td, R_gi, bias, med


def preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td_ms, b_g, R_gi):
    """Forster-style body-frame triangular-kernel preintegration at each frame k=1..n-2.
    Pulls R_G(t_k) OUTSIDE the integral so:
      a_tri^w[k] = R_G(t_k) @ (sgn * a_bar_g[k] - B_bar_g[k] @ b_a) + g_w
    Completely independent of pose trajectory R_G(t_k)! Uses ONLY 300 Hz IMU!
    Returns (a_bar_g [n,3], B_bar_g [n,3,3], dt, acc_clip_flag [n])."""
    tf = t_frames + td_ms * 1e-3
    n = len(tf)
    dt = float(np.median(np.diff(tf)))
    idx_f = np.searchsorted(t_imu, tf)
    a_bar_g = np.zeros((n, 3), dtype=np.float64)
    B_bar_g = np.zeros((n, 3, 3), dtype=np.float64)
    clip_flag = np.zeros(n, dtype=bool)

    for k in range(1, n - 1):
        t_prev, t_curr, t_next = tf[k - 1], tf[k], tf[k + 1]
        dt1, dt2_k = t_curr - t_prev, t_next - t_curr
        i0 = max(0, idx_f[k - 1] - 1)
        i1 = min(len(t_imu) - 1, idx_f[k + 1] + 1)
        # First integrate relative orientation from t_prev to t_next, recording R_rel at t_curr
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
            # Split at t_curr if straddling t_curr for an exact R_at_curr
            sub_segs = [(ta, t_curr), (t_curr, tb)] if (ta < t_curr < tb) else [(ta, tb)]
            dt_seg = max(t_imu[i + 1] - t_imu[i], 1e-9)
            for sa, sb in sub_segs:
                dts = sb - sa
                if dts <= 0:
                    continue
                tm = 0.5 * (sa + sb)
                alpha = (tm - t_imu[i]) / dt_seg
                wm = (1.0 - alpha) * gyro[i] + alpha * gyro[i + 1] - b_g
                am = (1.0 - alpha) * acc[i] + alpha * acc[i + 1]
                max_a = max(max_a, float(np.max(np.abs(am))))
                R_mid = R_cur @ Rot.from_rotvec(0.5 * wm * dts).as_matrix()
                wt = ((tm - t_prev) / dt1 * dts / dt1) if tm <= t_curr else ((t_next - tm) / dt2_k * dts / dt2_k)
                seg_data.append((wt, R_mid, am))
                R_cur = R_cur @ Rot.from_rotvec(wm * dts).as_matrix()
                if not passed_curr and sb >= t_curr - 1e-12:
                    R_at_curr = R_cur.copy()
                    passed_curr = True
        if not seg_data:
            continue
        # Shift frame so relative rotation at t_curr is Identity: dR_i(tau) = R_at_curr^T @ R_mid(tau)
        # Then in gripper frame at t_curr: dR_g(tau) @ R_gi = R_gi @ dR_i(tau)
        R_at_curr_T = R_at_curr.T
        a_int = np.zeros(3)
        B_int = np.zeros((3, 3))
        w_sum = 0.0
        for wt, R_mid, am in seg_data:
            dRi = R_at_curr_T @ R_mid
            M = R_gi @ dRi  # gripper frame at t_curr <- IMU frame at tau
            a_int += wt * (M @ am)
            B_int += wt * M
            w_sum += wt
        if w_sum > 0:
            a_bar_g[k] = a_int / w_sum
            B_bar_g[k] = B_int / w_sum
        if max_a > 38.5:  # near 4g = 39.22 m/s^2 saturation
            clip_flag[k] = True
    return a_bar_g, B_bar_g, dt, clip_flag


def fit_local_flank_gravity(p_G, R_G, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip_flag, ws, we):
    """Estimate local world gravity vector g_w_local strictly on local +/-4s non-holdout flanks [ws, we)
    Local estimation removes the slow orientation drift of the reference frame."""
    idx = np.arange(max(1, ws + 1), min(len(p_G) - 1, we - 1))
    ok = non_hold[idx] & non_hold[idx - 1] & non_hold[idx + 1] & (~clip_flag[idx])
    idx = idx[ok]
    if len(idx) < 20:
        return None
    dt2 = dt * dt
    a_gt = (p_G[idx + 1] - 2.0 * p_G[idx] + p_G[idx - 1]) / dt2
    ddR = (R_G[idx + 1] - 2.0 * R_G[idx] + R_G[idx - 1]) / dt2
    a_pred_nog = (sgn * np.einsum("nij,nj->ni", R_G[idx], a_bar_g[idx])
                  - np.einsum("nij,njk,k->ni", R_G[idx], B_bar_g[idx], b_a)
                  - np.einsum("nij,j->ni", ddR, t_gi))
    res_g = a_gt - a_pred_nog
    # Robust coordinate-wise Huber estimate of gravity, started at the median
    g0 = np.median(res_g, axis=0)
    sol = least_squares(lambda g: (res_g - g[None, :]).ravel(), g0, loss="huber", f_scale=0.5).x
    return sol


def shift_nonhold_poses(p_G, R_G, t_frames, non_hold, td_ms):
    """Shift non-holdout anchor poses by +td_ms strictly using contiguous non-holdout segments."""
    if abs(td_ms) < 1e-6:
        return p_G.copy(), R_G.copy()
    p_s = p_G.copy()
    R_s = R_G.copy()
    dt_s = td_ms * 1e-3
    # Process each contiguous run of non_hold == True independently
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
            tq = t_frames[k] + dt_s
            if ts[0] <= tq <= ts[-1]:
                p_s[k] = [np.interp(tq, ts, ps[:, ax]) for ax in range(3)]
                R_s[k] = slerp(tq).as_matrix()
            elif tq > ts[-1]:
                # Small linear/rotvec extrapolation strictly from last 2 non-holdout frames (a-2 -> a-1)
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


def shift_holdout_readout(p_full, R_full, t_frames, a, b, td_ms):
    """Shift estimated wrist-camera-time trajectory [a-1 .. b] back by -td_ms to exact head-cube timestamps t_frames[a:b]."""
    if abs(td_ms) < 1e-6:
        return p_full[a:b].copy(), R_full[a:b].copy()
    idx = np.arange(a - 1, b + 1)
    t_cam = t_frames[idx] + td_ms * 1e-3
    p_seg = p_full[idx]
    R_seg = R_full[idx]
    t_eval = np.clip(t_frames[a:b], t_cam[0], t_cam[-1])
    p_out = np.column_stack([np.interp(t_eval, t_cam, p_seg[:, ax]) for ax in range(3)])
    R_out = Slerp(t_cam, Rot.from_matrix(R_seg))(t_eval).as_matrix()
    return p_out, R_out
