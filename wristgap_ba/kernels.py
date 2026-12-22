"""Compiled inner loops of the solver."""
import numpy as np
from numba import njit


@njit(cache=True)
def schur_acc(W, cam, pt, Vinv, gp, n_c, n_pts, dof):
    S = np.zeros((n_c, n_c)); rhs = np.zeros(n_c); m = len(cam)
    order = np.argsort(pt); Y = np.zeros((m, dof, 3))
    for i in range(m):
        V = Vinv[pt[i]]
        for r in range(dof):
            for c in range(3):
                Y[i, r, c] = W[i, r, 0] * V[0, c] + W[i, r, 1] * V[1, c] + W[i, r, 2] * V[2, c]
            rhs[cam[i] * dof + r] += Y[i, r, 0] * gp[pt[i], 0] + Y[i, r, 1] * gp[pt[i], 1] + Y[i, r, 2] * gp[pt[i], 2]
    s = 0
    while s < m:
        e = s; p = pt[order[s]]
        while e < m and pt[order[e]] == p:
            e += 1
        for x in range(s, e):
            i = order[x]; bi = cam[i] * dof
            for y in range(s, e):
                j = order[y]; bj = cam[j] * dof
                for r in range(dof):
                    a0, a1, a2 = Y[i, r, 0], Y[i, r, 1], Y[i, r, 2]
                    for c in range(dof):
                        S[bi + r, bj + c] += a0 * W[j, c, 0] + a1 * W[j, c, 1] + a2 * W[j, c, 2]
        s = e
    return S, rhs


@njit(cache=True)
def back_sub(W, cam, pt, dx, n_pts, dof):
    out = np.zeros((n_pts, 3))
    for i in range(len(cam)):
        b = cam[i] * dof
        for r in range(dof):
            for c in range(3):
                out[pt[i], c] += W[i, r, c] * dx[b + r]
    return out


@njit(cache=True)
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@njit(cache=True)
def _add(H, N, g, st, J, nb, w, r, toN):
    for x in range(nb):
        s1 = st[x]
        for i in range(3):
            g[s1 + i] += w * (J[x, 0, i] * r[0] + J[x, 1, i] * r[1] + J[x, 2, i] * r[2])
        for y in range(nb):
            s2 = st[y]
            for i in range(3):
                for j in range(3):
                    b = w * (J[x, 0, i] * J[y, 0, j] + J[x, 1, i] * J[y, 1, j] + J[x, 2, i] * J[y, 2, j])
                    H[s1 + i, s2 + j] += b
                    if toN:
                        N[s1 + i, s2 + j] += b


@njit(cache=True)
def _kernel(kc, e, scale, al):
    if kc == 1:
        return 1.0 / (1.0 + (e / scale) ** 2)
    if kc == 2:
        s = min(1.0, 2.0 * scale / (scale + e * e)); return s * s
    if abs(al - 2.0) < 1e-6:
        return 1.0
    x = e / scale; b = abs(al - 2.0)
    return (x * x / b + 1.0) ** (al / 2.0 - 1.0)


@njit(cache=True)
def priors_core(H, g, c, R, dg, dbg, dof, w_acc, w_vel, build, a0, L, e0, e1, am, a0s, ap, RgT, sgn, abar, Bbar, ba, lic, liccam, gw, dt2,
                huber, kc, scale, al, edge, rotjac, wdg, use_bg, dtk, dRg, rg, w2g, wbg2):
    n = H.shape[0]; N = np.zeros((n, n)) if build else np.zeros((1, 1))
    ae = np.zeros((L, 3)); hubs = np.ones(L); go = L * dof; bo = L * dof + 3; wv2 = w_vel * w_vel; I = np.eye(3)
    for t in range(-1, L):
        r = c[a0 + t + 1] - c[a0 + t]
        for k in range(3):
            if t >= 0:
                H[t * dof + k, t * dof + k] += wv2; g[t * dof + k] -= wv2 * r[k]
            if t + 1 < L:
                H[(t + 1) * dof + k, (t + 1) * dof + k] += wv2; g[(t + 1) * dof + k] += wv2 * r[k]
            if t >= 0 and t + 1 < L:
                H[t * dof + k, (t + 1) * dof + k] -= wv2; H[(t + 1) * dof + k, t * dof + k] -= wv2
    st = np.zeros(8, np.int64); J = np.zeros((8, 3, 3))
    for t in range(-1, L + 1):
        is_edge = t == -1 or t == L
        if (t == -1 and not e0) or (t == L and not e1):
            continue
        li = a0 + t; cm, c0, cp = am[li], a0s[li], ap[li]
        Rm = R[li - 1] @ RgT; Rc = R[li] @ RgT; Rp = R[li + 1] @ RgT
        va = sgn * abar[li] - Bbar[li] @ ba
        lev = (cm * Rm + c0 * Rc + cp * Rp) @ lic
        r = (cm * c[li - 1] + c0 * c[li] + cp * c[li + 1]) - lev - (Rc @ va + gw + dg) * dt2
        rn = np.sqrt(np.sum(r * r))
        hub = min(1.0, huber * dt2 / max(rn, 1e-12)) if huber > 0 else 1.0
        if (not is_edge) and kc > 0:
            hub = _kernel(kc, rn / dt2 * (w_acc * dt2), scale, al)
        if is_edge:
            w = hub / ((edge * dt2) ** 2)
        else:
            ae[t] = r / dt2; hubs[t] = hub; w = w_acc * w_acc * hub
        nb = 0
        if t - 1 >= 0:
            st[nb] = (t - 1) * dof; J[nb] = cm * I; nb += 1
        if 0 <= t < L:
            st[nb] = t * dof; J[nb] = c0 * I; nb += 1
        if t + 1 < L:
            st[nb] = (t + 1) * dof; J[nb] = cp * I; nb += 1
        st[nb] = go; J[nb] = -dt2 * I; nb += 1
        if dof == 6 and rotjac:
            if 0 <= t < L:
                st[nb] = t * 6 + 3; J[nb] = R[li] @ _skew(RgT @ (dt2 * va + c0 * lic)); nb += 1
            if t - 1 >= 0:
                st[nb] = (t - 1) * 6 + 3; J[nb] = cm * (R[li - 1] @ _skew(liccam)); nb += 1
            if t + 1 < L:
                st[nb] = (t + 1) * 6 + 3; J[nb] = cp * (R[li + 1] @ _skew(liccam)); nb += 1
        _add(H, N, g, st, J, nb, w, r, build and not is_edge)
    w2 = 1.0 / (wdg ** 2)
    for k in range(3):
        H[go + k, go + k] += w2; g[go + k] += w2 * dg[k]
    if dof == 6:
        for q in range(-1, L):
            nb = 0
            if q >= 0:
                st[nb] = q * 6 + 3; J[nb] = -dRg[q + 1].T; nb += 1
            if q + 1 < L:
                st[nb] = (q + 1) * 6 + 3; J[nb] = I; nb += 1
            if use_bg:
                st[nb] = bo; J[nb] = dtk[q + 1] * I; nb += 1
            _add(H, N, g, st, J, nb, w2g, rg[q + 1], False)
        if use_bg:
            for k in range(3):
                H[bo + k, bo + k] += wbg2; g[bo + k] += wbg2 * dbg[k]
    return N, ae, hubs
