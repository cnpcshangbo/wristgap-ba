"""Primary rig: episode layout, camera model, gyroscope integration and image pairs for calibration.

Episode ranges index the 30 Hz rows of the public dataset. Hands are called A and B as in the data files.
"""
import json
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import paths


def window_span(d,a,b):
    blocked=d.hold.copy();blocked[a:b]=False
    ws=max(0,a-120);we=min(d.n,b+120)
    before=np.where(blocked[:a])[0];after=np.where(blocked[b:])[0]
    if len(before):ws=max(ws,before[-1]+1)
    if len(after): we=min(we,b+after[0])
    assert not blocked[ws:we].any()
    if d.phase=='val':assert not d.real[ws:we].any()
    return int(ws),int(we)


def make_dataset_ns(ep, g, phase, p_ref, R_ref, ps_g, t_frames, t_imu, gyro, acc,
                    hold_real, windows, poison=True):
    """Collect one hand of one episode. Reference poses in masked frames are overwritten with NaN."""
    cfg = EP_CFG[ep]
    n = cfg["n"]
    hold = hold_real.copy()
    for a, b in windows:
        hold[a:b] = True
    ok = (~hold) & (ps_g == 1)
    p = p_ref.copy()
    R = R_ref.copy()
    if poison:
        p[~ok] = np.nan
        R[~ok] = np.nan
    for a, b in windows:
        assert ok[a - 1] and ok[b] and not ok[a:b].any(), f"Bad window [{a},{b}) on {ep}_{g}"
    assert not (hold_real & ok).any()
    K, D = load_calib_640(g)
    return SimpleNamespace(
        ep=ep, g=g, phase=phase, cfg=cfg, n=n, t=t_frames,
        dt=float(np.median(np.diff(t_frames))),
        p=p, R=R, ok=ok, real=hold_real.copy(), hold=hold,
        windows=list(windows), K=K, D=D, u=t_imu, gyro=gyro, acc=acc,
    )


def load_handeye(g):
    """Initial hand-eye transform, fitted once per hand on ep1 by minimizing the epipolar error."""
    tgc_d = json.loads((paths.CONFIG / "handeye.json").read_text())
    return dict(
        Rgc=np.array(tgc_d[g]["R_gc"], dtype=np.float64),
        tgc=np.array(tgc_d[g]["t_gc_mm"], dtype=np.float64) / 1000.0,
    )


def get_window_span(d, a, b, span_clip=False):
    if span_clip:
        return window_span(d, a, b)
    return max(0, a - 120), min(d.n, b + 120)


def match_pairs_crop(d,video):
    """SIFT matches with relative rotation for 10-frame pairs outside the gaps, using the fixed image crop."""
    mask=np.zeros((400,640),np.uint8); mask[:,:MASK_X[d.g]]=255
    sift=cv2.SIFT_create(nfeatures=1200); bf=cv2.BFMatcher(cv2.NORM_L2)
    cache={}
    def feat(i):
        assert d.ok[i]
        if i not in cache:
            kp,f=sift.detectAndCompute(video[i],mask)
            cache[i]=(undistort_kb_rays(np.array([k.pt for k in kp]).reshape(-1,2),d.K,d.D),f)
        return cache[i]
    pairs=[]
    offset=4 if d.ep=='ep1' else 2
    starts=sorted(set(range(0,d.n-12,15)) | set(range(2,d.n-12,offset)))
    for i in starts:
        j=i+10
        if not d.ok[i:j+1].all() or np.linalg.norm(d.p[j]-d.p[i])<0.03: continue
        r,f=feat(i); s,h=feat(j)
        if min(len(r),len(s))<30: continue
        good=[(m.queryIdx,m.trainIdx) for m,b in bf.knnMatch(f,h,k=2) if m.distance<0.72*b.distance]
        if len(good)<25: continue
        x,y=np.array(good).T
        a,b=r[x],s[y]; z=(a[:,2]>.25)&(b[:,2]>.25)
        if z.sum()<25: continue
        a,b=a[z],b[z]
        q,v=a[:,:2]/a[:,2:],b[:,:2]/b[:,2:]
        try:
            E,m=cv2.findEssentialMat(q,v,np.eye(3),cv2.RANSAC,.999,.003)
            if E is None or m is None or m.sum()<20: continue
            nn,r21,_,_=cv2.recoverPose(E,q,v,np.eye(3),mask=m)
        except cv2.error: continue
        if nn<20: continue
        pairs.append((i,j,a[m.ravel()>0],b[m.ravel()>0],r21.T))
    return pairs


EP_CFG = {
    "ep1": {
        "off": 1200, "n": 2306,
        "hold": [(300, 450), (900, 1050), (1500, 1650), (2100, 2250)],
    },
    "ep2": {
        "off": 3506, "n": 593,
        "hold": [(100, 250), (350, 500)],
    },
}


# Fixed crop of the baseline: image columns right of this value (at 640 px width) are ignored.
MASK_X = {"A": 380, "B": 470}


CAM_KEY = {"A": "mono_2", "B": "mono_1"}


IMU_KEY = {"A": "left_hand", "B": "right_hand"}


def load_calib_640(grip):
    c = json.load(open(paths.episode_dir("ep1") / "calibration/in_take_charuco/calibration.json"))
    fe = c["intrinsics"][CAM_KEY[grip]]["fisheye"]
    K = np.array(fe["K"], dtype=np.float64)
    K[:2, :] /= 3.0  # 1920x1200 -> 640x400
    D = np.array(fe["D"], dtype=np.float64)
    return K, D


def undistort_kb_rays(pts_px, K, D):
    """Exact Newton-Raphson inversion of Kannala-Brandt fisheye model.
    Returns unit 3D rays (N, 3) in camera frame (z > 0)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xd = (pts_px[:, 0] - cx) / fx
    yd = (pts_px[:, 1] - cy) / fy
    rd = np.hypot(xd, yd)
    k1, k2, k3, k4 = D
    theta = rd.copy()
    for _ in range(12):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - rd
        df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        step = f / np.maximum(df, 1e-8)
        theta = np.clip(theta - step, 0.0, np.pi * 0.49)
    scale = np.where(rd > 1e-10, np.sin(theta) / np.maximum(rd, 1e-10), 1.0)
    ux = xd * scale
    uy = yd * scale
    uz = np.cos(theta)
    rays = np.column_stack([ux, uy, uz])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


def project_kb(X_cam, K, D):
    """Project 3D points in camera frame (N, 3) -> pixel coords (N, 2) via Kannala-Brandt."""
    x, y, z = X_cam[:, 0], X_cam[:, 1], X_cam[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    theta_d = theta * (1.0 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4)
    s = np.where(r > 1e-10, theta_d / np.maximum(r, 1e-10), 1.0)
    u = K[0, 0] * (x * s) + K[0, 2]
    v = K[1, 1] * (y * s) + K[1, 2]
    return np.column_stack([u, v])


def load_video_gray(grip, off, n):
    vid = f"{paths.UMI_DATASET}/videos/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, off)
    frames = []
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame from {vid}")
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def integrate_gyro_steps(t_imu, gyro, t_frames, bias=np.zeros(3)):
    n = len(t_frames)
    dRs = np.zeros((n - 1, 3, 3))
    idx = np.searchsorted(t_imu, t_frames)
    for k in range(n - 1):
        i0 = max(0, idx[k] - 1)
        i1 = min(len(t_imu) - 1, idx[k + 1] + 1)
        t0, t1 = t_frames[k], t_frames[k + 1]
        R = np.eye(3)
        for i in range(i0, i1):
            a = max(t_imu[i], t0)
            b = min(t_imu[i + 1], t1)
            if b <= a:
                continue
            dt = b - a
            w = 0.5 * (gyro[i] + gyro[i + 1]) - bias
            R = R @ Rot.from_rotvec(w * dt).as_matrix()
        dRs[k] = R
    return dRs


def fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, hold_windows):
    """Fit (td, R_gi, bias) on non-holdout frames ONLY; return bridged rotations R_G_est."""
    dR_g = R_G[:-1].swapaxes(1, 2) @ R_G[1:]
    valid = non_hold[:-1] & non_hold[1:]
    w_g = Rot.from_matrix(dR_g[valid]).as_rotvec()
    dt_med = np.median(np.diff(t_frames))

    best = None
    for td in np.linspace(-10, 10, 21):
        tf = t_frames + td * 1e-3
        dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=np.zeros(3))
        w_i = Rot.from_matrix(dR_i[valid]).as_rotvec()
        b = np.zeros(3)
        for _ in range(4):
            X = w_i - b * dt_med
            U, _, Vt = np.linalg.svd(w_g.T @ X)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            R_gi = U @ D @ Vt
            err_i = (R_gi.T @ w_g.T).T - w_i
            b = -np.mean(err_i, axis=0) / dt_med
        dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=b)
        pred = R_gi @ dR_i[valid] @ R_gi.T
        dR = pred.swapaxes(1, 2) @ dR_g[valid]
        ang = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        med = float(np.median(ang))
        if best is None or med < best[0]:
            best = (med, td, R_gi, b, dR_i)
    med, td, R_gi, bias, dR_i = best

    R_est = R_G.copy()
    for (a, b_end) in hold_windows:
        R_fwd = np.zeros((b_end - a + 2, 3, 3))
        R_fwd[0] = R_G[a - 1]
        for k in range(a - 1, b_end):
            R_fwd[k - (a - 1) + 1] = R_fwd[k - (a - 1)] @ (R_gi @ dR_i[k] @ R_gi.T)
        d_end = Rot.from_matrix(R_fwd[-1].T @ R_G[b_end]).as_rotvec()
        L = float(b_end - (a - 1))
        for i in range(b_end - a):
            frac = (i + 1) / L
            R_est[a + i] = R_fwd[i + 1] @ Rot.from_rotvec(frac * d_end).as_matrix()
    return R_est, td, R_gi, bias, med


def smooth_window_positions(p_obs, w_obs, p_start, p_end, lam_vel=1.0, lam_acc=20.0):
    """Exact linear MAP smoother over a holdout window [a, b) with anchored endpoints p_start (a-1), p_end (b).
    Variables: p[0..L-1] (in meters), minimizing:
      sum_t w_obs[t] * ||p[t] - p_obs[t]||^2 + lam_acc * sum ||p[t+1] - 2p[t] + p[t-1]||^2
    Note: solved per-axis as a banded linear system (exact global optimum)."""
    L = len(p_obs)
    # Augmented vector includes fixed boundaries p[-1]=p_start, p[L]=p_end (and p[-2], p[L+1] if desired)
    H = np.zeros((L, L), dtype=np.float64)
    rhs = np.zeros((L, 3), dtype=np.float64)
    # Data terms
    for t in range(L):
        if w_obs[t] > 0:
            H[t, t] += w_obs[t]
            rhs[t] += w_obs[t] * p_obs[t]
    # 1st-diff (small velocity reg for conditioning)
    for t in range(-1, L):
        # p[t+1] - p[t]
        i, j = t, t + 1
        val = lam_vel
        if 0 <= i < L and 0 <= j < L:
            H[i, i] += val; H[j, j] += val; H[i, j] -= val; H[j, i] -= val
        elif i == -1 and 0 <= j < L:
            H[j, j] += val; rhs[j] += val * p_start
        elif 0 <= i < L and j == L:
            H[i, i] += val; rhs[i] += val * p_end
    # 2nd-diff smoothness: p[t-1] - 2 p[t] + p[t+1] for t = 0..L-1
    for t in range(L):
        # coeffs: (t-1, +1), (t, -2), (t+1, +1)
        terms = [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]
        const = np.zeros(3)
        free = []
        for idx, coef in terms:
            if idx == -1:
                const += coef * p_start
            elif idx == L:
                const += coef * p_end
            else:
                free.append((idx, coef))
        for i1, c1 in free:
            rhs[i1] -= lam_acc * c1 * const
            for i2, c2 in free:
                H[i1, i2] += lam_acc * c1 * c2
    return np.linalg.solve(H, rhs)
