"""Pure geometry, fitting and contour-cleanup helpers extracted from ``scan2dxf``.

Everything in this module is independent of the DXF writer, the GUI and the
module-level ``say()`` logger, so it can be imported and unit-tested on its own.
"""

import math
import os

import numpy as np
from scipy.spatial import cKDTree

BAND_F = float(os.environ.get("BAND_F", "0.7"))
# 0.5-0.55 matches set 7 but shrinks set 8 holes; 0.7 is the no-regression compromise

# Geometry acceptance bands used by stage B.  They are module constants so the unit tests can pin them.
SLOT_W_MIN = 3.2
SLOT_W_MAX = 4.8  # a laser slot is wider than the nominal 4 mm because of the beam
MIN_LEDGE_MM = 0.30
MAX_LEDGE_MM = 1.0
MAX_LEDGE_LEN = 2.5

SLIVER_NECK_MM = 0.70
SLIVER_PATH_MM = 1.50
SLIVER_DEPTH_MM = 1.20
SLIVER_ASPECT = 0.35
SLIVER_FLANK_DEG = 25.0


def wmed(a, w):
    o = np.argsort(a)
    c = np.cumsum(np.array(w)[o])
    return np.array(a)[o][np.searchsorted(c, c[-1] / 2)]


def tls(P):
    c = P.mean(0)
    vt = np.linalg.svd(P - c, full_matrices=False)[2]
    return c, vt[0]


def turn(d1, d2):
    return math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))


def pct(a, q):
    return float(np.percentile(a, q))


def path_dir(P, at_end, span=1.2):
    """Unit direction of a polyline near one of its ends, measured over `span` mm."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return None
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if sl[-1] < 1e-9:
        return None
    if at_end:
        j = min(max(int(np.searchsorted(sl, max(sl[-1] - span, 0.0), side="right")) - 1, 0), len(P) - 2)
        v = P[-1] - P[j]
    else:
        j = min(max(int(np.searchsorted(sl, min(span, sl[-1]), side="right")), 1), len(P) - 1)
        v = P[j] - P[0]
    L = float(np.hypot(*v))
    return v / L if L > 1e-9 else None


def smooth_join(Pa, Pb, max_deg=35.0):
    """True when two consecutive pieces meet smoothly; a sharp apex must stay a node, not be merged away."""
    d1 = path_dir(Pa, True)
    d2 = path_dir(Pb, False)
    if d1 is None or d2 is None:
        return True
    return abs(turn(d1, d2)) <= max_deg


def line_circle(ln, cen, rad):
    """Intersections of an infinite line {c,d} with a circle; returns the two points or None."""
    w = ln["c"] - cen
    b = float(w @ ln["d"])
    cc = float(w @ w) - rad * rad
    disc = b * b - cc
    if disc < 0:
        return None
    s = math.sqrt(disc)
    return ln["c"] + ln["d"] * (-b - s), ln["c"] + ln["d"] * (-b + s)


def trim_arc(A_, q, at_end):
    """Cut a circular-arc item back to the rim intersection q, dropping any laser nub past it."""
    xy = A_["cxy"]
    i = int(np.argmin(np.hypot(*(xy - q).T)))
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if at_end:
        if i >= 3 and sl[-1] - sl[i] <= 2.5:
            A_["cxy"] = np.vstack([xy[:i], q])
    else:
        if len(xy) - i >= 3 and sl[i] <= 2.5:
            A_["cxy"] = np.vstack([q, xy[i + 1:]])


def step_clean(P):
    """A short connector that shifts sideways between two near-parallel walls is a crisp step, not a diagonal chamfer."""
    P = [np.array(q, float) for q in P]
    n = len(P)
    nfix = 0
    changed = True
    while changed and n > 4:
        changed = False
        for s0 in range(n):
            A0, A1, B0, B1 = P[s0 - 1], P[s0], P[(s0 + 1) % n], P[(s0 + 2) % n]
            la, lb = np.hypot(*(A1 - A0)), np.hypot(*(B1 - B0))
            cl = np.hypot(*(B0 - A1))
            if la < 4.5 or lb < 4.5 or not (0.4 <= cl <= 2.5):
                continue
            da, db = (A1 - A0) / la, (B1 - B0) / lb
            if abs(turn(da, db)) > 22:
                continue
            u = da + db
            un = np.hypot(*u)
            if un < 1e-6:
                continue
            u = u / un
            nv = np.array([-u[1], u[0]])
            off = abs((B0 - A1) @ nv)
            if not (MIN_LEDGE_MM <= off <= MAX_LEDGE_MM):
                continue
            cdir = (B0 - A1) / cl
            # already a clean step or a collinear run
            if abs(cdir @ u) < 0.35 or abs(cdir @ nv) < 0.15:
                continue
            if abs(u[1]) >= abs(u[0]):
                m = A1 if A1[1] >= B0[1] else B0
            else:
                m = A1 if A1[0] >= B0[0] else B0
            X1 = m + nv * ((A1 - m) @ nv)
            X2 = m + nv * ((B0 - m) @ nv)
            if np.hypot(*(X1 - X2)) < 0.2:
                continue
            P[s0] = X1
            P[(s0 + 1) % n] = X2
            nfix += 1
            changed = True
            break
    return np.array(P), nfix


def blend_half_pts(pts, mirror_pts, mirror_dense, gate=1.5):
    """Average one contour half with the mirrored other half wherever the two pair up.
    Returns the blended half and the median half-to-half residual (mm); blending averages the
    tracing noise of both halves instead of inheriting the cleaner half's one-sided offset."""
    Tv = cKDTree(mirror_pts)
    Tm = cKDTree(mirror_dense)
    out = np.array(pts, float)
    res = []
    for i_ in range(1, len(out) - 1):
        dv_, jv = Tv.query(out[i_])
        if dv_ < gate:
            out[i_] = (out[i_] + mirror_pts[jv]) / 2
            res.append(dv_)
        else:
            dd_, jj = Tm.query(out[i_])
            if dd_ < gate:
                out[i_] = (out[i_] + mirror_dense[jj]) / 2
                res.append(dd_)
    return out, (float(np.median(res)) if res else 0.0)


def band_edge(o, win, pf, Iin, m_, band_f=None):
    """Index of the caliper edge inside a hole-side brightness profile.
    A visible far wall gives a dark band; the cut edge sits `band_f` of the way through it."""
    f = BAND_F if band_f is None else band_f
    idx = np.where(win & (pf < (Iin + m_) / 2))[0]
    return int(round(o[idx.min()] + f * (o[idx.max()] - o[idx.min()]))) if len(idx) else 6


def sliver_clean(P, neck=SLIVER_NECK_MM, min_path=SLIVER_PATH_MM, min_depth=SLIVER_DEPTH_MM,
                 max_aspect=SLIVER_ASPECT, max_flank=SLIVER_FLANK_DEG):
    """Collapse scratch-induced needles that leave a wall and return to it.
    A needle has a narrow base (<= neck), a long and deep excursion, and its flanking walls
    continue in nearly the same direction.  A real sharp corner has a base that is wide
    relative to its depth and/or flanking walls at a large angle, so it is kept."""
    Q = np.asarray(P, float)
    removed = 0
    P0 = Q[0].copy() if len(Q) else None
    while len(Q) >= 6:
        m = len(Q)
        hit = False
        for i in range(m):
            R = np.roll(Q, -i, axis=0)
            seg = np.hypot(*np.diff(np.r_[R, R[:1]], axis=0).T)
            cum = np.r_[0, np.cumsum(seg)]
            for j in range(2, m - 1):
                if cum[j] > 12.0:
                    break
                if cum[j] < min_path:
                    continue
                v = R[j] - R[0]
                ch = float(np.hypot(*v))
                if ch > neck:
                    continue
                sub = R[:j + 1]
                Lv = float(np.hypot(*v))
                if Lv < 1e-9:
                    depth = float(np.max(np.hypot(*(sub - R[0]).T)))
                else:
                    depth = float(np.max(np.abs((sub - R[0]) @ np.array([-v[1], v[0]]) / Lv)))
                if depth < min_depth or ch / depth > max_aspect:
                    continue
                din = R[0] - R[-1]
                dout = R[j + 1] - R[j]
                if np.hypot(*din) < 1e-9 or np.hypot(*dout) < 1e-9:
                    continue
                ang = math.degrees(math.acos(float(np.clip(din @ dout / (np.hypot(*din) * np.hypot(*dout)), -1, 1))))
                if ang > max_flank:
                    continue
                Q = np.vstack([[0.5 * (R[0] + R[j])], R[j + 1:]])
                removed += 1
                hit = True
                break
            if hit:
                break
        if not hit:
            break
    if P0 is not None and len(Q):
        k0 = np.where(np.all(np.abs(Q - P0) < 1e-9, axis=1))[0]
        if len(k0):
            Q = np.roll(Q, -int(k0[0]), axis=0)
    return Q, removed


def _axis(v):
    ang = abs(math.degrees(math.atan2(v[1], v[0]))) % 90
    return min(ang, 90 - ang) < 2.0


def jog_refine(P, C):
    """Refit a short connector between two long straight edges as its own straight line."""
    P = [np.array(q, float) for q in P]
    n = len(P)
    tC = cKDTree(C)
    nC = len(C)
    nfix = 0
    res = {}
    for s0 in range(n):
        for k in (1, 2):
            ia, t, ib = (s0 - 1) % n, (s0 + k) % n, (s0 + k + 1) % n
            A0, A1, B0, B1 = P[ia], P[s0], P[t], P[ib]
            la, lb = np.hypot(*(A1 - A0)), np.hypot(*(B1 - B0))
            run = [P[(s0 + j) % n] for j in range(k + 1)]
            rl = sum(np.hypot(*(run[j + 1] - run[j])) for j in range(k))
            if la < 4.5 or lb < 4.5 or rl > 3.5 or rl < 0.3:
                continue
            if _axis(A1 - A0) or _axis(B1 - B0):
                continue
            da, db = (A1 - A0) / la, (B1 - B0) / lb
            ca, cb = tC.query(A1)[1], tC.query(B0)[1]
            fwd = (cb - ca) % nC
            bwd = (ca - cb) % nC
            if min(fwd, bwd) > 400:
                continue
            if fwd <= bwd:
                ids = [(ca + j) % nC for j in range(-30, fwd + 31)]
            else:
                ids = [(ca - j) % nC for j in range(-30, bwd + 31)]
            R = C[ids]
            dA = np.abs((R - A1) @ np.array([-da[1], da[0]]))
            dB = np.abs((R - B0) @ np.array([-db[1], db[0]]))
            m = (dA > 0.12) & (dB > 0.12)
            # keep the contiguous middle part
            if m.sum() < 6:
                continue
            Rm = R[m]
            c = Rm.mean(0)
            u_ = np.linalg.svd(Rm - c)[2][0]
            # rims that share an axis mean an axis-aligned step, not a diagonal chamfer
            uc = B0 - A1
            Lc = float(np.hypot(*uc))
            if Lc > 0.3 and _axis(uc):
                uc = uc / Lc
                nc = np.array([-uc[1], uc[0]])
                t_ = (Rm - A1) @ uc
                d_ = np.abs((Rm - A1) @ nc)
                near = (t_ > 0.05) & (t_ < Lc - 0.05) & (d_ < 0.45)
                if near.sum() >= 4 and pct(d_[near], 95) < 0.18:
                    u_ = uc
                    c = A1 + uc * (Lc / 2)
            if np.ptp((Rm - c) @ u_) < 0.45:
                continue
            cr1 = da[0] * u_[1] - da[1] * u_[0]
            cr2 = u_[0] * db[1] - u_[1] * db[0]
            if abs(cr1) < 0.2 or abs(cr2) < 0.2:
                continue

            def inter(p0, d0, p1, d1):
                cr = d0[0] * d1[1] - d0[1] * d1[0]
                return p0 + d0 * (((p1 - p0)[0] * d1[1] - (p1 - p0)[1] * d1[0]) / cr)

            X1 = inter(A0, da, c, u_)
            X2 = inter(c, u_, B0, db)
            if np.hypot(*(X1 - A1)) > 1.6 or np.hypot(*(X2 - B0)) > 1.6:
                continue
            if (X2 - X1) @ u_ < 0:
                continue
            res[s0] = (k, [X1, X2])
            break
    used = set()
    newP = []
    for i in range(n):
        if i in used:
            continue
        if i in res:
            k, nv = res[i]
            newP.extend(nv)
            used.update((i + j) % n for j in range(k + 1))
            nfix += 1
        else:
            newP.append(P[i])
    return np.array(newP), nfix
