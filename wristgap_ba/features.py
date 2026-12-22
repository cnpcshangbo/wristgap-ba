"""Feature tracks under the fisheye model, triangulation and initial camera positions in a gap."""
import cv2
import numpy as np

from . import rig


def triangulate_track_vec(centers, dirs):
    I = np.eye(3)
    P = I[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
    A = P.sum(axis=0)
    if np.linalg.cond(A) > 1e5:
        return None
    b = np.einsum("nij,nj->i", P, centers)
    return np.linalg.solve(A, b)


def init_cpu_pnp_smooth(tracks, a, b_end, is_anchor, c_known, R_C_prior, K, D):
    """Per-frame position from landmarks triangulated in the flanks, followed by a linear smoother between the ends."""
    L = b_end - a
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
        X = triangulate_track_vec(cs, ds)
        if X is None or not np.all(np.isfinite(X)):
            continue
        ok_cnt = 0
        for o in anc_obs:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            if np.linalg.norm(Xc) < 0.14 or np.linalg.norm(Xc) > 7.5 or Xc[2] < 0.02:
                continue
            uv = rig.project_kb(Xc[None, :], K, D)[0]
            if np.hypot(uv[0] - o[1], uv[1] - o[2]) < 3.0:
                ok_cnt += 1
        if ok_cnt < 2:
            continue
        for o in tr:
            if a <= o[0] < b_end:
                anc_pts_by_f[o[0]].append((o[1], o[2], o[3], X))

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
            uv_p = rig.project_kb(Xc[vz], K, D)
            err = np.hypot(uv_p[:, 0] - uv_arr[vz, 0], uv_p[:, 1] - uv_arr[vz, 1])
            cnt = int((err < 4.5).sum())
            if cnt > best_cnt:
                best_cnt = cnt; best_c = cc
        if best_c is not None and best_cnt >= 5:
            init_obs_c[i] = best_c
            init_obs_w[i] = min(best_cnt, 30) / 10.0

    if (init_obs_w > 0).any():
        return rig.smooth_window_positions(init_obs_c, init_obs_w, c_start, c_end, lam_vel=0.2, lam_acc=15.0)
    return c_lin


def build_tracks_crop(frames, win_start, win_end, K, D, mask_x, R_C_prior,
                               gyro_klt_fixed=False, dR_cam_gyro=None):
    """BIT-FOR-BIT identical to rc.build_local_tracks when gyro_klt_fixed=False (preserving exact 4..mask_x-2
    KLT tracking border), while also storing original raw pixels (u, v) for exact Kannala-Brandt BA."""
    mask = np.zeros((400, 640), dtype=np.uint8)
    mask[:, :mask_x] = 255
    mask[:8, :] = 0; mask[-8:, :] = 0; mask[:, :8] = 0

    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    klt_init = dict(**klt_params, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    active, finished, next_tid = {}, [], 0

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32)
            if gyro_klt_fixed:
                rays0 = rig.undistort_kb_rays(p0.astype(np.float64), K, D)
                rays1_pred = rays0 @ dR_cam_gyro[fi - 1]
                ok_p = rays1_pred[:, 2] > 0.05
                p1_init = p0.copy()
                if ok_p.any():
                    p1_init[ok_p] = rig.project_kb(rays1_pred[ok_p], K, D).astype(np.float32)
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), p1_init.reshape(-1, 1, 2), **klt_init)
                rays1 = rig.undistort_kb_rays(p1.reshape(-1, 2).astype(np.float64), K, D)
                rays0_pred = rays1 @ dR_cam_gyro[fi - 1].T
                ok_b = rays0_pred[:, 2] > 0.05
                p0_init = p1.reshape(-1, 2).copy()
                if ok_b.any():
                    p0_init[ok_b] = rig.project_kb(rays0_pred[ok_b], K, D).astype(np.float32)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, p0_init.reshape(-1, 1, 2), **klt_init)
            else:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), None, **klt_params)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, None, **klt_params)
            fb = np.linalg.norm(p0 - p0r.reshape(-1, 2), axis=1)
            p1_2d = p1.reshape(-1, 2)
            new_active = {}
            for tid, pt, s1, s2, e_fb in zip(tids, p1_2d, st1.ravel(), st2.ravel(), fb):
                u, v = float(pt[0]), float(pt[1])
                if s1 == 1 and s2 == 1 and e_fb < 0.7 and 4 <= u < mask_x - 2 and 4 <= v < 396:
                    active[tid].append((fi, u, v))
                    new_active[tid] = active[tid]
                else:
                    if len(active[tid]) >= 5:
                        finished.append(active[tid])
            active = new_active

        if (fi - win_start) % 4 == 0 or len(active) < 120:
            m = mask.copy()
            for tr in active.values():
                u, v = tr[-1][1:]
                cv2.circle(m, (int(round(u)), int(round(v))), 10, 0, -1)
            need = 280 - len(active)
            if need > 10:
                cs = cv2.goodFeaturesToTrack(im, maxCorners=need, qualityLevel=0.01, minDistance=10, mask=m, blockSize=5)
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
        rays = rig.undistort_kb_rays(pts, K, D)
        ok = rays[:, 2] > 0.28
        if ok.sum() < 4:
            continue
        obs = [(sub[i][0], rays[i, 0] / rays[i, 2], rays[i, 1] / rays[i, 2], rays[i], pts[i, 0], pts[i, 1])
               for i in range(len(sub)) if ok[i]]
        tracks.append(obs)

    # SIFT tracks that link revisited views
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, 5))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], mask)
        if desc is not None and len(kps) >= 20:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = rig.undistort_kb_rays(pts, K, D)
            feats[fi] = (pts, rays, desc)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[ry] = rx
    kfv = [fi for fi in kf_idx if fi in feats]
    nk = len(kfv)
    R_kf = np.array([R_C_prior[fi] for fi in kfv])
    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        cands = {i + s for s in (1, 2, 4, 8) if i + s < nk}
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 10:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 10).astype(int)]
        cands.update(rev)
        f1 = kfv[i]; _, r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]; _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, nn in ms if m.distance < 0.72 * nn.distance and r1[m.queryIdx, 2] > 0.28 and r2[m.trainIdx, 2] > 0.28]
            if len(good) < 12: continue
            p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
            p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.005)
            except cv2.error:
                continue
            if E is None or inl is None or int(inl.sum()) < 12: continue
            for m, ok in zip(good, inl.ravel().astype(bool)):
                if ok: union((f1, m.queryIdx), (f2, m.trainIdx))
    sift_groups = {}
    for node in list(parent.keys()):
        sift_groups.setdefault(find(node), []).append(node)
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f: by_f[fi] = ki
        if len(by_f) < 3: continue
        obs = []
        for fi, ki in sorted(by_f.items()):
            pt = feats[fi][0][ki]; ray = feats[fi][1][ki]
            obs.append((fi, ray[0] / ray[2], ray[1] / ray[2], ray, pt[0], pt[1]))
        tracks.append(obs)
    return tracks
