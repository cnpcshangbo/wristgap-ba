"""Two-sided visual-inertial smoother for one gap (Section 4 of the paper).

Weight modes
  vce          variance components with exact redundancy (Eqs. 3-4)
  vce_gravity  the same, plus a penalty on the change of the gravity estimate; only used by the earlier sealed pipeline
  count        number of observations as redundancy (Liu et al., Sensors 2022)
  fixed        constant weight w_fixed, optionally with a robust kernel on the inertial residual
The rule of Li et al. (Sensors 2022) is available through li_wnom, which replaces every weight update.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import features, kernels


DEFAULTS = dict(
    sig_flank_min=0.05, sig_flank_fallback=0.7, w_init_num=2.0, w_init_lo=1000.0, w_init_hi=5000.0,
    tri_min_angle_deg=2.0, max_depth_m=7.0, frame_cov_cap=40, max_pts=1500, min_z_tri=0.16,
    w_vel=8.0, bg_prior_sigma=0.025, lm_lambda0=1e-2, lm_decay=0.7, min_vis_depth_m=0.12,
    step_clip_pos_m=0.08, step_clip_rot_rad=0.05, step_clip_dg=0.5, step_clip_dbg=0.02, step_clip_pt_m=0.2,
    vrms_floor=0.1, vrms_fallback=0.6, r_eff_min=3.0,
    s0_maxpx=45.0, s1_maxpx=12.0, s2_maxpx=5.5, s3_maxpx=4.0,
    s0_cauchy=7.0, s1_cauchy=2.5, s2_cauchy=1.8, s3_cauchy=1.3, n_iter_s012=15, n_iter_s3=20,
)


INT_KEYS = {"frame_cov_cap", "max_pts", "n_iter_s012", "n_iter_s3"}


def merged_consts(C):
    out = dict(DEFAULTS)
    if C:
        out.update(C)
    for k in INT_KEYS:
        out[k] = int(round(out[k]))
    return out


def _barron_rho(x, alpha):
    if abs(alpha - 2.0) < 1e-6:
        return 0.5 * x * x
    if abs(alpha) < 1e-6:
        return np.log1p(0.5 * x * x)
    b = abs(alpha - 2.0)
    return b / alpha * ((x * x / b + 1.0) ** (alpha / 2.0) - 1.0)


def _barron_logZ(alpha):
    xs = np.linspace(-60.0, 60.0, 24001)
    return float(np.log(np.trapz(np.exp(-_barron_rho(xs, alpha)), xs)))


_BARRON_GRID = [2.0, 1.0, 0.5, 0.0, -1.0, -2.0]
_BARRON_LOGZ = None         # normalising constants, filled on first use


def barron_select_alpha(e_norm):
    """Adaptive Barron (2019): per-window shape alpha by minimum NLL over a fixed grid.
    e_norm: per-frame accel residual magnitudes normalised by the current sigma."""
    global _BARRON_LOGZ
    if _BARRON_LOGZ is None:
        _BARRON_LOGZ = {a: _barron_logZ(a) for a in _BARRON_GRID}
    best, best_a = np.inf, 2.0
    for a in _BARRON_GRID:
        nll = float(np.sum(_barron_rho(e_norm, a))) + len(e_norm) * _BARRON_LOGZ[a]
        if nll < best:
            best, best_a = nll, a
    return best_a


def reweight(v, mode, gamma_vis, dg_coeff, w_min, w_max, dt2, C):
    """Recompute the window weight for (mode, gamma, clip) from the stored stage-1 statistics."""
    v = dict(v)
    if mode in ('vce', 'vce_gravity'):
        ra, rv = max(v['r_acc_ex'], C['r_eff_min']), v['r_vis_ex']
    else:
        ra, rv = v['n_acc'], v['n_visrow']
    sig = float(np.sqrt(v['sse_a'] / ra))
    vrms = float(np.sqrt(v['sse_v'] / max(rv, 1.0))) if v['n_visrow'] > 0 else C['vrms_fallback']
    if not np.isfinite(vrms) or vrms < C['vrms_floor']:
        vrms = C['vrms_fallback']
    vis_eff = gamma_vis * np.sqrt(v['nbar']) * vrms
    dgc = 0.0 if mode != 'vce_gravity' else dg_coeff
    mse = float(np.sqrt(max(sig ** 2 + dgc * v['dg_ex_norm'] ** 2, 1e-6)))
    v.update(r_eff_acc=ra, sig_a_vce=sig, vrms=vrms, vis_eff=vis_eff, sig_a_mse=mse, w_vce=float(np.clip(vis_eff / (mse * dt2), w_min, w_max)))
    return v


def li_weight(d, w_nom, lo=1.0, hi=1e7, k=2.0):
    """Eq. 5 (Li et al., doi:10.3390/s22249836). Returns (inertial weight, sigma in px, sigma' in px, degrees of freedom)."""
    dof = d["n_visrow"] - 3.0 * d["n_pts"] - 6.0 * d["n_free"]
    s = np.sqrt(d["sse_v_raw"] / max(dof, 1.0)) / d["fx"]
    sp = k * s / np.log10(1.0 / s ** 2)
    return float(np.clip(d["fx"] * sp * w_nom, lo, hi)), float(s * d["fx"]), float(sp * d["fx"]), float(dof)


def solve_gap(
    tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
    a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w_ep, gw_loc, l_ic, dt, K_ba, D_ba,
    c_init_150, flank_rms_loc,
    # second-difference stencil for uneven frame times (default +1, -2, +1)
    am=None, a0_st=None, ap=None, dt_steps=None,
    # Optional cross-gripper ArUco cube 3D position anchors {fi: (c_cc, sigma_m, err, depth)}:
    cc_anchors=None, cc_huber_m=0.035,
    huber_acc_mps2=2.0, use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
    progressive_stage0=True, w_dg_sigma=1.0,
    gamma_vis=1.5, dg_coeff=0.0, combine_dof36="dof6",
    w_min=500.0, w_max=25000.0,
    gyro_sigma_deg=0.15, early_6dof=False, edge_sigma_mps2=0.45,
    prefix=None,
    n_estimates=4, hold_first=False, li_wnom=None, mode='vce', w_fixed=None, kernel='huber', kernel_scale=None, C=None,
):
    """Solve one gap [a, b_end) and return (positions, rotations, #landmarks, #observations, median px, dg, dbg, diagnostics).

    prefix: dict that caches the first two stages, which do not depend on the weighting method.
    n_estimates: number of weight estimates; above 4 the last stage is repeated. hold_first keeps the first one (Fig. 4)."""
    assert li_wnom is None or prefix is None
    C = merged_consts(C)
    L = b_end - a
    n_win = win_end - win_start
    fx, fy = K_ba[0, 0], K_ba[1, 1]
    dt2 = dt * dt
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    c[a - win_start:b_end - win_start] = c_init_150.copy()
    delta_g = np.zeros(3, dtype=np.float64)
    delta_bg = np.zeros(3, dtype=np.float64)

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    a_bar_w = a_bar_g[win_start:win_end]
    B_bar_w = B_bar_g[win_start:win_end]
    n_full = len(a_bar_g)
    am_w = np.ones(n_win) if am is None else am[win_start:win_end]
    a0_w = np.full(n_win, -2.0) if a0_st is None else a0_st[win_start:win_end]
    ap_w = np.ones(n_win) if ap is None else ap[win_start:win_end]
    dts_full = np.full(n_full - 1, dt) if dt_steps is None else dt_steps

    R_gc_T = R_gc.T
    l_ic_cam = R_gc_T @ l_ic
    gw_ref = gw_loc if gw_loc is not None else g_w_ep

    sig_flank = flank_rms_loc if (np.isfinite(flank_rms_loc) and flank_rms_loc > C['sig_flank_min']) else C['sig_flank_fallback']
    w_init = float(np.clip(C['w_init_num'] / (sig_flank * dt2), C['w_init_lo'], C['w_init_hi']))

    def triangulate_balanced(c_cur, R_cur, max_px_init=12.0, min_z=0.16, max_pts=1500):
        cand_X, cand_obs, cand_fset = [], [], []
        for tr in tracks:
            valid_o = [o for o in tr if is_anchor[o[0]] or (a <= o[0] < b_end)]
            if len(valid_o) < 3 or not any(a <= o[0] < b_end for o in valid_o):
                continue
            lidx = [o[0] - win_start for o in valid_o]
            cs_pts = c_cur[lidx]
            ds = np.array([R_cur[li] @ o[3] for li, o in zip(lidx, valid_o)])
            if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < C['tri_min_angle_deg']:
                continue
            X = features.triangulate_track_vec(cs_pts, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                if Xc[2] < min_z or Xc[2] > C['max_depth_m']:
                    continue
                err = np.hypot(fx * (Xc[0] / Xc[2] - o[1]), fy * (Xc[1] / Xc[2] - o[2]))
                if err < max_px_init:
                    good_o.append((li, o[1], o[2], o[4], o[5]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return (np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32),
                    np.zeros(0), np.zeros(0), np.zeros((0, 2)))
        if n_cand <= max_pts:
            chosen = list(range(n_cand))
        else:
            chosen_set = set()
            frame_cov = np.zeros(L, dtype=int)
            by_len = np.argsort([-len(o) for o in cand_obs])
            by_frame = [[] for _ in range(L)]
            for idx in by_len:
                for fi_f in cand_fset[idx]:
                    by_frame[fi_f].append(idx)
            for fi_f in np.argsort([len(lst) for lst in by_frame]):
                for idx in by_frame[fi_f]:
                    if frame_cov[fi_f] >= C['frame_cov_cap'] or len(chosen_set) >= max_pts:
                        break
                    if idx not in chosen_set:
                        chosen_set.add(idx)
                        for ff in cand_fset[idx]:
                            frame_cov[ff] += 1
            for idx in by_len:
                if len(chosen_set) >= max_pts:
                    break
                chosen_set.add(int(idx))
            chosen = sorted(chosen_set)

        X_arr = np.array([cand_X[i] for i in chosen], dtype=np.float64)
        oc, op, oxn, oyn, ouv = [], [], [], [], []
        for new_pid, orig_i in enumerate(chosen):
            for li, xn, yn, u, v in cand_obs[orig_i]:
                oc.append(li); op.append(new_pid); oxn.append(xn); oyn.append(yn); ouv.append((u, v))
        return (X_arr, np.array(oc, np.int32), np.array(op, np.int32),
                np.array(oxn, np.float64), np.array(oyn, np.float64), np.array(ouv, np.float64))

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, w_vel=None, build_N_acc=False):
        a0_i = a - win_start
        kc = {'huber': 0, 'cauchy': 1, 'dcs': 2, 'barron': 3}[kernel] if _KST['active'] else 0
        al = _KST['alpha'] if _KST.get('alpha') is not None else 2.0
        e0 = bool(edge_sigma_mps2 > 0 and a - 2 >= win_start and is_anchor[a - 2])
        e1 = bool(edge_sigma_mps2 > 0 and b_end + 1 < win_end and is_anchor[b_end + 1])
        k = np.arange(-1, L) + a0_i
        if dof == 6:
            dtk = dts_full[win_start + k].astype(np.float64)
            Rb = Rot.from_rotvec(-np.asarray(dbg_cur)[None, :] * dtk[:, None]).as_matrix() if use_delta_bg else np.broadcast_to(np.eye(3), (L + 1, 3, 3))
            dRg = dR_cam_gyro[win_start + k] @ Rb
            rg = Rot.from_matrix(np.transpose(R_cur[k] @ dRg, (0, 2, 1)) @ R_cur[k + 1]).as_rotvec()
        else:
            dtk = np.zeros(L + 1); dRg = np.zeros((L + 1, 3, 3)); rg = np.zeros((L + 1, 3))
        f8 = lambda x: np.ascontiguousarray(x, dtype=np.float64)
        N_acc, acc_e, hubs = kernels.priors_core(H_aug, g_aug, f8(c_cur), f8(R_cur), f8(dg_cur), f8(dbg_cur), dof, float(w_acc_cur),
            float(C['w_vel'] if w_vel is None else w_vel), build_N_acc, a0_i, L, e0, e1, f8(am_w), f8(a0_w), f8(ap_w), f8(R_gc_T), float(sgn), f8(a_bar_w), f8(B_bar_w), f8(b_a),
            f8(l_ic), f8(l_ic_cam), f8(g_w_ep), dt2, float(huber_acc_mps2), kc, float(1.0 if kernel_scale is None else kernel_scale), float(al), float(edge_sigma_mps2),
            bool(use_rot_grav_jac), float(w_dg_sigma), bool(use_delta_bg), f8(dtk), f8(dRg), f8(rg), float((1.0 / np.radians(gyro_sigma_deg)) ** 2), float(1.0 / (C['bg_prior_sigma'] ** 2)))
        if cc_anchors:
            for fi, (c_cc, sig_m, _, _) in cc_anchors.items():
                t = fi - a
                if 0 <= t < L:
                    r = c_cur[a0_i + t] - c_cc
                    rn = np.linalg.norm(r)
                    hub = min(1.0, cc_huber_m / max(rn, 1e-12)) if cc_huber_m > 0 else 1.0
                    w2 = hub / (sig_m * sig_m); si = t * dof
                    H_aug[si:si+3, si:si+3] += w2 * np.eye(3); g_aug[si:si+3] += w2 * r
        return (N_acc if build_N_acc else None), acc_e, hubs

    def run_schur(c_cur, R_cur, dg_cur, dbg_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, obs_uv,
                  dof, n_iter, cauchy_px, w_acc_cur, compute_vce=False):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dbg_cur, X, np.inf, None
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = C['lm_lambda0']
        n_c = L * dof
        n_extra = 6 if (dof == 6 and use_delta_bg) else 3
        c_px = cauchy_px * cauchy_scale

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])
            z = np.maximum(Xc[:, 2], 0.05)
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            ex = fx * (Xc[:, 0] * inv_z - obs_xn)
            ey = fy * (Xc[:, 1] * inv_z - obs_yn)
            e = np.stack([ex, ey], axis=1)
            w = np.where(Xc[:, 2] > C['min_vis_depth_m'], 1.0 / (1.0 + (ex * ex + ey * ey) / (c_px * c_px)), 0.0)
            Jp = np.zeros((len(obs_cam), 2, 3), dtype=np.float64)
            Jp[:, 0, 0] = fx * inv_z; Jp[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
            Jp[:, 1, 1] = fy * inv_z; Jp[:, 1, 2] = -fy * Xc[:, 1] * inv_z2

            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)
            J_c = -J_X
            wJ_X = w[:, None, None] * J_X
            H_pp = np.zeros((n_pts, 3, 3), dtype=np.float64)
            g_p = np.zeros((n_pts, 3), dtype=np.float64)
            np.add.at(H_pp, obs_pt, np.einsum("mij,mik->mjk", wJ_X, J_X))
            np.add.at(g_p, obs_pt, np.einsum("mij,mi->mj", wJ_X, e))
            H_pp[:, 0, 0] += lam + 1e-4; H_pp[:, 1, 1] += lam + 1e-4; H_pp[:, 2, 2] += lam + 1e-4
            H_pp_inv = np.linalg.inv(H_pp)

            f_mask = is_free_obs
            f_cam = cam_fidx[f_mask]; f_pt = obs_pt[f_mask]
            f_w = w[f_mask]; f_e = e[f_mask]; f_JX = J_X[f_mask]
            if dof == 3:
                f_Jcam = J_c[f_mask]
            else:
                Xc_f = Xc[f_mask]; Jp_f = Jp[f_mask]
                skew = np.zeros((len(Xc_f), 3, 3), dtype=np.float64)
                skew[:, 0, 1] = -Xc_f[:, 2]; skew[:, 0, 2] = Xc_f[:, 1]
                skew[:, 1, 0] = Xc_f[:, 2];  skew[:, 1, 2] = -Xc_f[:, 0]
                skew[:, 2, 0] = -Xc_f[:, 1]; skew[:, 2, 1] = Xc_f[:, 0]
                f_Jcam = np.concatenate([J_c[f_mask], np.einsum("mij,mjk->mik", Jp_f, skew)], axis=2)

            wf_Jcam = f_w[:, None, None] * f_Jcam
            H_cc_diag = np.zeros((L, dof, dof), dtype=np.float64)
            g_c_arr = np.zeros((L, dof), dtype=np.float64)
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            np.add.at(g_c_arr, f_cam, np.einsum("mij,mi->mj", wf_Jcam, f_e))

            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)

            S_mat, rhs_schur = kernels.schur_acc(H_cp_obs, f_cam, f_pt, H_pp_inv, g_p, n_c, n_pts, dof)

            H_aug = np.zeros((n_c + n_extra, n_c + n_extra), dtype=np.float64)
            g_aug = np.zeros(n_c + n_extra, dtype=np.float64)
            for ci_i in range(L):
                H_aug[ci_i*dof:(ci_i+1)*dof, ci_i*dof:(ci_i+1)*dof] = H_cc_diag[ci_i]
            g_aug[:n_c] = g_c_arr.ravel()
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, build_N_acc=False)

            A_red = H_aug.copy()
            A_red[:n_c, :n_c] -= S_mat
            A_red[np.diag_indices_from(A_red)] += lam + 1e-3
            b_red = -g_aug
            b_red[:n_c] += rhs_schur
            try:
                dx_aug = np.linalg.solve(A_red, b_red)
            except np.linalg.LinAlgError:
                lam *= 10.0; continue

            dx_c = dx_aug[:n_c]
            dx_dg = dx_aug[n_c:n_c+3]
            dx_dbg = dx_aug[n_c+3:n_c+6] if n_extra == 6 else np.zeros(3)
            H_pc_dxc = kernels.back_sub(H_cp_obs, f_cam, f_pt, dx_c, n_pts, dof)
            dx_p = -np.einsum("nij,nj->ni", H_pp_inv, g_p + H_pc_dxc)

            dx_c_2d = dx_c.reshape(L, dof)
            dc_norm = np.linalg.norm(dx_c_2d[:, :3], axis=1)
            dx_c_2d[:, :3] *= np.where(dc_norm > C['step_clip_pos_m'], C['step_clip_pos_m'] / np.maximum(dc_norm, 1e-9), 1.0)[:, None]
            if dof == 6:
                dr_norm = np.linalg.norm(dx_c_2d[:, 3:6], axis=1)
                dx_c_2d[:, 3:6] *= np.where(dr_norm > C['step_clip_rot_rad'], C['step_clip_rot_rad'] / np.maximum(dr_norm, 1e-9), 1.0)[:, None]

            a0_i = a - win_start
            c_cur[a0_i:a0_i + L] += dx_c_2d[:, :3]
            if dof == 6:
                for ci_i in range(L):
                    R_cur[a0_i + ci_i] = R_cur[a0_i + ci_i] @ Rot.from_rotvec(dx_c_2d[ci_i, 3:6]).as_matrix()
            dg_cur = dg_cur + np.clip(dx_dg, -C['step_clip_dg'], C['step_clip_dg'])
            if n_extra == 6:
                dbg_cur = dbg_cur + np.clip(dx_dbg, -C['step_clip_dbg'], C['step_clip_dbg'])
            X = X + np.clip(dx_p, -C['step_clip_pt_m'], C['step_clip_pt_m'])
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * C['lm_decay'], 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        z = np.maximum(Xc[:, 2], 0.05)
        ex = fx * (Xc[:, 0] / z - obs_xn)
        ey = fy * (Xc[:, 1] / z - obs_yn)
        err_px = np.hypot(ex, ey)
        med_px = float(np.median(err_px))

        vce_info = None
        if compute_vce:
            Rc_obs = R_cur[obs_cam]
            inv_z = 1.0 / z; inv_z2 = inv_z * inv_z
            w = np.where(Xc[:, 2] > C['min_vis_depth_m'], 1.0 / (1.0 + (ex * ex + ey * ey) / (c_px * c_px)), 0.0)
            Jp = np.zeros((len(obs_cam), 2, 3), dtype=np.float64)
            Jp[:, 0, 0] = fx * inv_z; Jp[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
            Jp[:, 1, 1] = fy * inv_z; Jp[:, 1, 2] = -fy * Xc[:, 1] * inv_z2
            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)
            J_c = -J_X
            wJ_X = w[:, None, None] * J_X
            H_pp = np.zeros((n_pts, 3, 3), dtype=np.float64)
            np.add.at(H_pp, obs_pt, np.einsum("mij,mik->mjk", wJ_X, J_X))
            H_pp[:, 0, 0] += 1e-4; H_pp[:, 1, 1] += 1e-4; H_pp[:, 2, 2] += 1e-4
            H_pp_inv = np.linalg.inv(H_pp)
            f_mask = is_free_obs
            f_cam = cam_fidx[f_mask]; f_pt = obs_pt[f_mask]
            f_w = w[f_mask]; f_JX = J_X[f_mask]
            if dof == 3:
                f_Jcam = J_c[f_mask]
            else:
                Xc_f = Xc[f_mask]; Jp_f = Jp[f_mask]
                skew = np.zeros((len(Xc_f), 3, 3), dtype=np.float64)
                skew[:, 0, 1] = -Xc_f[:, 2]; skew[:, 0, 2] = Xc_f[:, 1]
                skew[:, 1, 0] = Xc_f[:, 2];  skew[:, 1, 2] = -Xc_f[:, 0]
                skew[:, 2, 0] = -Xc_f[:, 1]; skew[:, 2, 1] = Xc_f[:, 0]
                f_Jcam = np.concatenate([J_c[f_mask], np.einsum("mij,mjk->mik", Jp_f, skew)], axis=2)
            wf_Jcam = f_w[:, None, None] * f_Jcam
            H_cc_diag = np.zeros((L, dof, dof), dtype=np.float64)
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)
            S_mat, _ = kernels.schur_acc(H_cp_obs, f_cam, f_pt, H_pp_inv, np.zeros((n_pts, 3)), n_c, n_pts, dof)
            H_vis_red = np.zeros((n_c + n_extra, n_c + n_extra), dtype=np.float64)
            for ci_i in range(L):
                H_vis_red[ci_i*dof:(ci_i+1)*dof, ci_i*dof:(ci_i+1)*dof] = H_cc_diag[ci_i]
            H_vis_red[:n_c, :n_c] -= S_mat

            H_aug = H_vis_red.copy()
            g_dummy = np.zeros(n_c + n_extra, dtype=np.float64)
            N_acc, acc_e_mps2, acc_hubs = add_priors(
                H_aug, g_dummy, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, build_N_acc=True
            )
            A_red = H_aug.copy()
            A_red[np.diag_indices_from(A_red)] += 1e-3
            in_vis = Xc[:, 2] > C['min_vis_depth_m']
            n_vis_obs = int(np.sum(in_vis))
            if mode in ('vce', 'vce_gravity'):
                tr_acc = float(np.trace(np.linalg.solve(A_red, N_acc)))
                tr_vis = float(np.trace(np.linalg.solve(A_red, H_vis_red)))
                r_eff_acc = max(3.0 * L - tr_acc, C['r_eff_min'])
                r_vis_den = 2.0 * n_vis_obs - 3.0 * n_pts - tr_vis
            else:  # observation counts
                r_eff_acc = 3.0 * L
                r_vis_den = 2.0 * n_vis_obs
                tr_acc = 0.0; tr_vis = 0.0
            sse_a = float(np.sum(acc_hubs[:, None] * (acc_e_mps2 ** 2)))
            # exact redundancies, recorded for every mode
            _tr_a = float(np.trace(np.linalg.solve(A_red, N_acc)))
            _tr_v = float(np.trace(np.linalg.solve(A_red, H_vis_red)))
            _sse_v = float(np.sum((w * (ex ** 2 + ey ** 2))[in_vis]))
            _dx = dict(n_acc=3.0 * L, n_visrow=2.0 * n_vis_obs, r_acc_ex=3.0 * L - _tr_a,
                       r_vis_ex=2.0 * n_vis_obs - 3.0 * n_pts - _tr_v, sse_a=sse_a, sse_v=_sse_v)
            sig_a_vce = float(np.sqrt(sse_a / r_eff_acc))

            r2_v = ex[in_vis] ** 2 + ey[in_vis] ** 2
            vrms = float(np.sqrt(np.sum(w[in_vis] * r2_v) / max(r_vis_den, 1.0))) if in_vis.any() else C['vrms_fallback']
            if not np.isfinite(vrms) or vrms < C['vrms_floor']:
                vrms = C['vrms_fallback']
            nbar = float(len(obs_cam)) / float(max(n_pts, 1))
            vis_eff = gamma_vis * np.sqrt(nbar) * vrms

            dg_ex = dg_cur + (g_w_ep - gw_ref)
            dg_ex_norm = float(np.linalg.norm(dg_ex))
            dgc = 0.0 if mode != 'vce_gravity' else dg_coeff
            sig_a_mse = float(np.sqrt(max(sig_a_vce ** 2 + dgc * (dg_ex_norm ** 2), 1e-6)))
            w_vce = float(np.clip(vis_eff / (sig_a_mse * dt2), w_min, w_max))
            li = dict(sse_v_raw=float(np.sum((ex ** 2 + ey ** 2)[in_vis])), n_visrow=2.0 * n_vis_obs, n_pts=int(n_pts), n_free=L, fx=float(fx))
            if li_wnom is not None:
                w_vce = li_weight(li, li_wnom, w_min, w_max)[0]
            vce_info = dict(
                li=li,
                dof=dof, r_eff_acc=r_eff_acc, sig_a_vce=sig_a_vce, dg_ex_norm=dg_ex_norm,
                sig_a_mse=sig_a_mse, vis_eff=vis_eff, vrms=vrms, nbar=nbar, w_vce=w_vce,
                acc_e=acc_e_mps2.copy(), acc_hubs=acc_hubs.copy(), tr_acc=tr_acc, n_vis_obs=n_vis_obs,
                n_pts=int(n_pts), dg_ex=dg_ex.copy(), dg=dg_cur.copy(), **_dx,
            )

        return c_cur, R_cur, dg_cur, dbg_cur, X, med_px, vce_info

    # five-stage schedule
    _KST = dict(active=False, alpha=None)
    w_hist = [w_init]
    if prefix is not None and prefix:
        c, R_C, delta_g, delta_bg, v1 = prefix['c'].copy(), prefix['R'].copy(), prefix['dg'].copy(), prefix['dbg'].copy(), prefix['v1']
        d12 = 6 if early_6dof else 3
    else:
        if progressive_stage0:
            X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s0_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
            c, R_C, delta_g, delta_bg, X, _, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 3, C['n_iter_s012'], C['s0_cauchy'], w_init, False)

        d12 = 6 if early_6dof else 3
        X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s1_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
        c, R_C, delta_g, delta_bg, X, _, v1 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, d12, C['n_iter_s012'], C['s1_cauchy'], w_init, True)
        if prefix is not None:
            prefix.update(c=c.copy(), R=R_C.copy(), dg=delta_g.copy(), dbg=delta_bg.copy(), v1=v1)
    if prefix is not None and v1 is not None:
        v1 = reweight(v1, mode, gamma_vis, dg_coeff, w_min, w_max, dt2, C)
    w1 = v1["w_vce"] if v1 is not None else w_init
    if w_fixed is not None:
        w1 = float(w_fixed)
    _KST['active'] = True
    if kernel == 'barron' and v1 is not None:
        _KST['alpha'] = barron_select_alpha(np.linalg.norm(v1['acc_e'], axis=1) * w1 * dt2 / (1.0 if kernel_scale is None else kernel_scale))
    w_hist.append(w1)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s2_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
    c, R_C, delta_g, delta_bg, X, _, v2 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, d12, C['n_iter_s012'], C['s2_cauchy'], w1, True)
    w2 = v2["w_vce"] if v2 is not None else w1
    if w_fixed is not None:
        w2 = float(w_fixed)
    if kernel == 'barron' and v2 is not None:
        _KST['alpha'] = barron_select_alpha(np.linalg.norm(v2['acc_e'], axis=1) * w2 * dt2 / (1.0 if kernel_scale is None else kernel_scale))
    w_hist.append(w2)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s3_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
    c, R_C, delta_g, delta_bg, X, med_px, v3 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 6, C['n_iter_s3'], C['s3_cauchy'], w2, True)
    w_3 = v3["w_vce"] if v3 is not None else w2
    if w_fixed is not None:
        w_3 = float(w_fixed)
    w_hist.append(w_3)
    if combine_dof36 == "geo":
        w_final = float(np.clip(np.sqrt(w2 * w_3), w_min, w_max))
    elif combine_dof36 == "min":
        w_final = float(np.clip(min(w2, w_3), w_min, w_max))
    else:
        w_final = w_3
    w_hist.append(w_final)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s3_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
    c, R_C, delta_g, delta_bg, X, med_px, v4 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 6, C['n_iter_s3'], C['s3_cauchy'], w_final, True)

    traj, used = [v1, v2, v3, v4], [w_init, w1, w2, w_final]
    for _ in range(n_estimates - 4):
        w = used[-1] if traj[-1] is None else w1 if hold_first else traj[-1]["w_vce"]
        X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=C['s3_maxpx'], min_z=C['min_z_tri'], max_pts=C['max_pts'])
        c, R_C, delta_g, delta_bg, X, med_px, v = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 6, C['n_iter_s3'], C['s3_cauchy'], w, True)
        traj.append(v); used.append(w)

    a0_i = a - win_start
    diag = dict(
        traj=traj, w_used=used,
        w_init=w_init, w_hist=w_hist, w_final=w_final,
        v1=v1, v2=v2, v3=v3, v4=v4,
        dg_norm=float(np.linalg.norm(delta_g)),
        dbg_dps=float(np.degrees(np.linalg.norm(delta_bg))),
        n_cc_anchors=(len(cc_anchors) if cc_anchors else 0),
    )
    return c[a0_i:a0_i + L], R_C[a0_i:a0_i + L], len(X), len(oc), med_px, delta_g, delta_bg, diag
