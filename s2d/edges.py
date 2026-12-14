"""Frame/shear measurement and per-face edge fitting for the scan2dxf engine.

Extracted verbatim from ``scan2dxf.main`` so the fitting pipeline stays importable
without tkinter or a display.  Every threshold, tolerance and diagnostic string is
preserved; ``fit_face_pieces`` only receives the shared ``OFF`` offset, the face id and
the ``say`` logger as explicit parameters.
"""

import math
import os

import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

from s2d.geom import (
    MAX_LEDGE_LEN,
    MAX_LEDGE_MM,
    MIN_LEDGE_MM,
    pct,
    smooth_join,
    tls,
    turn,
    wmed,
)

EPS = 0.30

# only near-axis edges may set the sheet shear; wider bevels are real part geometry
FRAME_ANGLE_TOL_DEG = 2.5


def is_stop_ledge(off, plen):
    """True for a real stop ledge (a deliberate lateral step), not a residual 0.2 mm tracing offset."""
    return MIN_LEDGE_MM <= abs(off) <= MAX_LEDGE_MM and plen <= MAX_LEDGE_LEN


def extract_pixel_contours(lab, faces0, Y0):
    """Outermost pixel contour of every stage-A face, shifted into scan coordinates."""
    pxc = {}
    for f in faces0:
        m = (lab == f["id"]).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0, :].astype(float)
        c[:, 1] += Y0
        pxc[f["id"]] = c
    return pxc


def measure_frame(pxc, a0, SC, say=None, tol_deg=FRAME_ANGLE_TOL_DEG):
    """Weighted horizontal/vertical axis angles of the traced contours (degrees)."""
    log = print if say is None else say
    Hh = []
    Vv = []
    for c in pxc.values():
        dp = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 4.0, True)[:, 0, :]
        for p, q in zip(dp, np.roll(dp, -1, axis=0)):
            v = q - p
            L = np.hypot(*v)
            if L < 15 * SC:
                continue
            ang = math.degrees(math.atan2(v[1], v[0])) % 180
            if min(ang, 180 - ang) < tol_deg:
                Hh.append((ang if ang < 90 else ang - 180, L))
            elif abs(ang - 90) < tol_deg:
                Vv.append((ang - 90, L))
    ah = wmed([x[0] for x in Hh], [x[1] for x in Hh]) if Hh else a0
    av = wmed([x[0] for x in Vv], [x[1] for x in Vv]) if Vv else a0
    log(
        "axis angles: H %.3f deg (%d segs), V %.3f deg (%d segs) -> shear %.3f deg"
        % (ah, len(Hh), av, len(Vv), ah - av)
    )
    return ah, av


def fit_edge(pts, sgn, d0, L, OFF, force=None, fdev=0.45):
    """Fit one edge as a straight line; returns a fit dict, or None when it is not straight enough."""
    if L < 0.8:
        return None
    tr = max(1, min(int(0.25 / 0.045), len(pts) // 4))
    P = pts[tr : len(pts) - tr] if len(pts) > 2 * tr + 3 else pts
    c, d = tls(P)
    nrm = np.array([-d[1], d[0]])
    dev = pct(np.abs((P - c) @ nrm), 95)
    if d @ d0 < 0:
        d = -d
    th = math.degrees(math.atan2(d[1], d[0]))
    ax = None
    AXTOL = 3.5 if L >= 3 else 7.0
    if abs(((th + 90) % 180) - 90) < AXTOL:
        ax = "H"
    elif abs(((th) % 180) - 90) < AXTOL:
        ax = "V"
    if ax and os.environ.get("DBGTILT"):
        tl = ((th + 90) % 180) - 90 if ax == "H" else (th % 180) - 90
        print("TILT L=%.1f tilt=%.2f dev=%.2f ax=%s c=(%.1f,%.1f)" % (L, tl, dev, ax, c[0], c[1]))
    if ax:  # snapping is only legitimate if the points really sit on the axis-parallel line (not merely on a slightly tilted one)
        devax = (
            pct(np.abs(P[:, 1] - np.median(P[:, 1])), 95)
            if ax == "H"
            else pct(np.abs(P[:, 0] - np.median(P[:, 0])), 95)
        )
        if devax > 0.30:
            ax = None
    if force:
        ax = force
        devax = (
            pct(np.abs(P[:, 1] - np.median(P[:, 1])), 95)
            if ax == "H"
            else pct(np.abs(P[:, 0] - np.median(P[:, 0])), 95)
        )
        if devax > fdev:
            return None
        dev = max(dev, 0.0) if dev < 0.45 else 0.44
    if not ((ax and dev < 0.45) or dev < 0.17):
        return None
    r = dict(fit=True, c=c, d=d, dev=dev, axis=ax)
    nout = np.array([d[1], -d[0]]) * sgn
    if ax == "H":
        r["coord"] = float(np.median(P[:, 1])) + OFF * np.sign(nout[1])
        r["d"] = np.array([np.sign(d[0]), 0.0])
    elif ax == "V":
        r["coord"] = float(np.median(P[:, 0])) + OFF * np.sign(nout[0])
        r["d"] = np.array([0.0, np.sign(d[1])])
    else:
        r["c"] = c + OFF * nout
    return r


def unstair(items, nV, sgn, OFF):
    """Trace a gently slanted staircase run faithfully instead of inventing axis steps."""
    out = []
    k = 0
    mS = len(items)
    nun = 0
    newV = []

    def small(x):
        return (
            x["t"] == "S"
            and not x.get("ledge")
            and not x.get("arc")
            and float(np.sum(np.hypot(*np.diff(x["pts"], axis=0).T))) <= 6
        )

    while k < mS:
        j = k
        if small(items[k]):
            while j + 1 < mS and small(items[j + 1]):
                j += 1
        if j - k + 1 >= 3:
            pts = items[k]["pts"]
            for q in range(k + 1, j + 1):
                pts = np.r_[pts, items[q]["pts"][1:]]
            ch = pts[-1] - pts[0]
            Lr = float(np.hypot(*ch))
            thr = abs(math.degrees(math.atan2(ch[1], ch[0])))
            tilt = min(abs(((thr + 90) % 180) - 90), abs((thr % 180) - 90))
            c_, d_ = tls(pts)
            n_ = np.array([-d_[1], d_[0]])
            dv_ = float(np.abs((pts - c_) @ n_).max())
            if 4.0 <= tilt <= 20 and Lr >= 3.0 and dv_ < 1.0:
                ap = (
                    cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), 0.10, False).reshape(-1, 2).astype(float)
                )
                ap[0] = pts[0]
                ap[-1] = pts[-1]
                if len(ap) == 2 and dv_ < 0.15:
                    r_ = fit_edge(pts, sgn, ch / Lr, Lr, OFF)
                    it_ = dict(t="S", v0=items[k]["v0"], v1=items[j]["v1"], pts=pts, len=Lr, fit=False, axis=None)
                    if r_:
                        it_.update(r_)
                    else:
                        it_["t"] = "C"
                    out.append(it_)
                else:
                    ids = [items[k]["v0"]] + [nV + len(newV) + q for q in range(len(ap) - 2)] + [items[j]["v1"]]
                    newV.extend(ap[1:-1])
                    for q in range(len(ap) - 1):
                        p0_, p1_ = ap[q], ap[q + 1]
                        Ls_ = float(np.hypot(*(p1_ - p0_)))
                        u_ = (p1_ - p0_) / max(Ls_, 1e-9)
                        out.append(
                            dict(
                                t="S",
                                v0=ids[q],
                                v1=ids[q + 1],
                                pts=np.array([p0_, p1_]),
                                len=Ls_,
                                fit=True,
                                axis=None,
                                c=p0_.copy(),
                                d=u_,
                                dev=0.05,
                                raw=True,
                            )
                        )
                nun += 1
                k = j + 1
                continue
        out.extend(items[k : j + 1])
        k = j + 1
    return out, nun, newV


def tooth_split(items, nV, say=None):
    """Keep a sharp stop-tooth on a curve as faithful raw pieces around its apex."""
    out = []
    newV = []
    ntk = 0
    for itx in items:
        P = itx["pts"]
        if itx["t"] != "C" or len(P) < 40 or itx.get("raw"):
            out.append(itx)
            continue
        W = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), 0.30, False).reshape(-1, 2).astype(float)
        cum = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        tr = cKDTree(P)
        wins = []
        for j in range(1, len(W) - 1):
            b_ = W[j]
            k = int(tr.query(b_)[1])
            if cum[k] < 3.0 or cum[-1] - cum[k] < 3.0:
                continue
            a_ = P[int(np.searchsorted(cum, cum[k] - 3.0))]
            c_ = P[min(int(np.searchsorted(cum, cum[k] + 3.0)), len(P) - 1)]
            ch_ = c_ - a_
            Lh_ = float(np.hypot(*ch_))
            if Lh_ < 2.0:
                continue
            sg_ = abs(ch_[0] * (b_ - a_)[1] - ch_[1] * (b_ - a_)[0]) / Lh_
            if __import__("os").environ.get("DBGT") and sg_ > 0.15:
                say("DBGT sag %.2f at %s" % (sg_, np.round(b_, 1)))
            if sg_ < 0.25:
                continue
            wins.append((int(np.searchsorted(cum, cum[k] - 2.5)), int(np.searchsorted(cum, cum[k] + 2.5))))
        if not wins:
            out.append(itx)
            continue
        wins.sort()
        mw = [list(wins[0])]
        for a_, b_ in wins[1:]:
            if a_ <= mw[-1][1]:
                mw[-1][1] = max(mw[-1][1], b_)
            else:
                mw.append([a_, b_])
        mw = [[max(a_, 0), min(b_, len(P) - 1)] for a_, b_ in mw]
        mw = [w_ for w_ in mw if w_[1] - w_[0] > 5]
        if not mw:
            out.append(itx)
            continue
        if mw[0][0] < 12:
            mw[0][0] = 0
        if len(P) - 1 - mw[-1][1] < 12:
            mw[-1][1] = len(P) - 1
        pos = 0
        first_v = itx["v0"]
        pieces = []
        for a_, b_ in mw:
            if a_ - pos >= 12:
                pieces.append(("C", pos, a_))
            pieces.append(("R", a_ if a_ - pos >= 12 else pos, b_))
            pos = b_
        if len(P) - 1 - pos >= 12:
            pieces.append(("C", pos, len(P) - 1))
        elif pieces:
            pieces[-1] = (pieces[-1][0], pieces[-1][1], len(P) - 1)
        bidx = [first_v]
        for q in range(len(pieces) - 1):
            newV.append(P[pieces[q][2]])
            bidx.append(nV + len(newV) - 1)
        bidx.append(itx["v1"])
        for q, (kind, a_, b_) in enumerate(pieces):
            seg = P[a_ : b_ + 1]
            if kind == "C":
                d_ = dict(itx)
                d_.pop("cxy", None)
                d_.update(pts=seg, v0=bidx[q], v1=bidx[q + 1], len=float(np.hypot(*(seg[-1] - seg[0]))))
                out.append(d_)
            else:
                ap = (
                    cv2.approxPolyDP(seg.astype(np.float32).reshape(-1, 1, 2), 0.10, False).reshape(-1, 2).astype(float)
                )
                ap[0] = seg[0]
                ap[-1] = seg[-1]
                ids = [bidx[q]]
                for z in ap[1:-1]:
                    newV.append(z)
                    ids.append(nV + len(newV) - 1)
                ids.append(bidx[q + 1])
                tseg = cKDTree(seg)
                ix = [int(tseg.query(z)[1]) for z in ap]
                for z in range(len(ap) - 1):
                    p0_, p1_ = ap[z], ap[z + 1]
                    Ls_ = float(np.hypot(*(p1_ - p0_)))
                    u_ = (p1_ - p0_) / max(Ls_, 1e-9)
                    sub = seg[min(ix[z], ix[z + 1]) : max(ix[z], ix[z + 1]) + 1]
                    c_ = p0_.copy()
                    d_ = u_
                    nz_ = len(ap) - 1
                    trim = 8
                    if (
                        nz_ >= 2 and (z == 0 or z == nz_ - 1)
                    ):  # flank pieces: fit the line over the long straight stretch next to the tooth (apex is rounded by blur), like the v9 edge fits
                        for span_ in (6.0, 4.0, 2.5):
                            if z == 0:
                                lo_, hi_ = int(np.searchsorted(cum, cum[a_] - span_)), a_ + ix[1] - trim
                            else:
                                lo_, hi_ = (
                                    a_ + ix[z] + trim,
                                    min(int(np.searchsorted(cum, cum[b_] + span_)), len(P) - 1),
                                )
                            if hi_ - lo_ < 15:
                                continue
                            ext = P[lo_ : hi_ + 1]
                            ce_, de_ = tls(ext)
                            ne_ = np.array([-de_[1], de_[0]])
                            if float(np.abs((ext - ce_) @ ne_).max()) < 0.12:
                                c_, d_ = ce_, (de_ if de_ @ u_ > 0 else -de_)
                                sub = None
                                break
                    if (
                        sub is not None and len(sub) >= 6
                    ):  # fit the line through the raw points: adjacent pieces then meet in a SHARP apex (intersection), like the v9 edge fits
                        c_, d_ = tls(sub)
                        if d_ @ u_ < 0:
                            d_ = -d_
                    out.append(
                        dict(
                            t="S",
                            v0=ids[z],
                            v1=ids[z + 1],
                            pts=(
                                seg[min(ix[z], ix[z + 1]) : max(ix[z], ix[z + 1]) + 1]
                                if sub is None
                                else (sub if len(sub) >= 2 else np.array([p0_, p1_]))
                            ),
                            len=Ls_,
                            fit=True,
                            axis=None,
                            c=c_,
                            d=d_,
                            dev=0.05,
                            raw=True,
                        )
                    )
        ntk += len(mw)
    return out, ntk, newV


def axis_rescue(items, sgn, OFF, fid, kept_t, say=None):
    """Force a short distorted piece squeezed between two axis edges onto the axis."""
    mR = len(items)
    nres = 0
    if mR < 3:
        return 0
    for i_ in range(mR):
        it_ = items[i_]
        pe_, ne_ = items[i_ - 1], items[(i_ + 1) % mR]
        if it_.get("axis") or it_.get("ledge") or it_.get("arc") or not (pe_.get("axis") and ne_.get("axis")):
            continue
        P_ = it_["pts"]
        pl_ = float(np.sum(np.hypot(*np.diff(P_, axis=0).T)))
        ch_ = P_[-1] - P_[0]
        Lc_ = float(np.hypot(*ch_))
        if __import__("os").environ.get("DBGR") and abs(P_[0][0] - 74.4) < 0.6:
            say(
                "DBGR %s %s %s %s pl %.1f ch %s"
                % (pe_.get("axis"), ne_.get("axis"), pe_["t"], ne_["t"], pl_, np.round(ch_, 2))
            )
        if pl_ > 12 or Lc_ < 0.8:
            continue
        aH = min(abs(((math.degrees(math.atan2(ch_[1], ch_[0])) + 90) % 180) - 90), 90)
        aV = abs(90 - aH)
        opts = []
        if pe_["axis"] == ne_["axis"]:
            A_ = pe_["axis"]
            perp_ = "H" if A_ == "V" else "V"
            opts.append((perp_, (aH if perp_ == "H" else aV), 22 if pl_ <= 6 else 8))
            if abs(pe_["coord"] - ne_["coord"]) < 0.5:
                opts.append((A_, (aH if A_ == "H" else aV), 8))
        else:
            lim_ = 22 if pl_ <= 4 else 8
            opts.append(("H", aH, lim_))
            opts.append(("V", aV, lim_))  # short leg: a nearly-axis continuation of the neighbour, not a chamfer
        opts = [o for o in opts if o[1] <= o[2]]
        if not opts:
            continue
        if os.environ.get("DBGKEEP"):
            print(
                "RESC (%.1f,%.1f) Lc %.1f pl %.1f aH %.1f aV %.1f n %d opts %s"
                % (P_[0][0], P_[0][1], Lc_, pl_, aH, aV, len(P_), opts)
            )
        if (
            not os.environ.get("NOKEEPTILT") and Lc_ >= 1.5 and 4.0 <= min(aH, aV) <= 22.0 and len(P_) >= 8
        ):  # a clean straight piece with a real tilt (not a rounded corner / noise): keep it slanted
            cs_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P_, axis=0).T))]
            Pm_ = P_[(cs_ > 0.6) & (cs_ < cs_[-1] - 0.6)]
            if len(Pm_) >= 8 and cs_[-1] >= 2.6:
                c2_, d2_ = tls(Pm_)
                dv2_ = pct(np.abs((Pm_ - c2_) @ np.array([-d2_[1], d2_[0]])), 95)
                tl2_ = abs(((math.degrees(math.atan2(d2_[1], d2_[0])) + 90) % 180) - 90)
                tl2_ = min(tl2_, 90 - tl2_)
                if os.environ.get("DBGKEEP"):
                    print(
                        "KEEPCHK (%.1f,%.1f) Lc %.1f pl %.1f tilt %.1f dv %.3f"
                        % (P_[0][0], P_[0][1], Lc_, pl_, tl2_, dv2_)
                    )
                if dv2_ < 0.06 and 5.0 <= tl2_ <= 14.0:
                    kept_t.add(fid)
                    say(
                        "kept-slanted piece at (%.1f,%.1f) len %.1f kept slanted (tilt %.1f deg, straightness %.3f mm)"
                        % (P_[0][0], P_[0][1], Lc_, tl2_, dv2_)
                    )
                    continue
        want_ = min(opts, key=lambda o: o[1])[0]
        r_ = fit_edge(P_, sgn, ch_ / Lc_, Lc_, OFF, force=want_, fdev=0.8)
        if r_:
            it_.update(r_)
            it_["t"] = "S"
            it_["len"] = Lc_
            nres += 1
            nbs = [
                q_ for q_ in (pe_, ne_) if q_.get("axis") == it_["axis"] and abs(q_["coord"] - it_["coord"]) < 0.5
            ]  # continue the neighbour's line exactly (no 0.2 mm jog)
            if nbs:
                it_["coord"] = max(nbs, key=lambda q_: q_.get("len", 0))["coord"]
    return nres


def plen(p):
    """Polyline path length."""
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def kasa_circle(P_):
    """Algebraic (Kasa) circle fit; returns centre and radius."""
    A_ = np.c_[2 * P_, np.ones(len(P_))]
    sol = np.linalg.lstsq(A_, (P_**2).sum(1), rcond=None)[0]
    c_ = sol[:2]
    r_ = math.sqrt(max(sol[2] + c_ @ c_, 0))
    return c_, r_


def find_ledge(P):
    """Locate a 0.3-1.0 mm lateral step inside one wall; returns the best ledge or None."""
    sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    Lc_ = sl_[-1]
    if Lc_ < 7.5:
        return None
    tq = np.arange(0, Lc_, 0.05)
    Q = np.c_[np.interp(tq, sl_, P[:, 0]), np.interp(tq, sl_, P[:, 1])]
    Wd = 3.0
    best_ = None
    for s0 in np.arange(Wd + 0.3, Lc_ - Wd - 0.3, 0.15):
        iL = (tq > s0 - Wd) & (tq < s0 - 0.3)
        iR = (tq > s0 + 0.3) & (tq < s0 + Wd)
        q0 = Q[np.searchsorted(tq, s0)]
        tau = Q[np.searchsorted(tq, s0 + Wd)] - Q[np.searchsorted(tq, s0 - Wd)]
        tau = tau / max(np.hypot(*tau), 1e-9)
        nu_ = np.array([-tau[1], tau[0]])
        a_ = (Q - q0) @ tau
        l_ = (Q - q0) @ nu_
        cL = np.polyfit(a_[iL], l_[iL], 2)
        cR = np.polyfit(a_[iR], l_[iR], 2)
        rL = float(np.sqrt(np.mean((np.polyval(cL, a_[iL]) - l_[iL]) ** 2)))
        rR = float(np.sqrt(np.mean((np.polyval(cR, a_[iR]) - l_[iR]) ** 2)))
        dl = cR[2] - cL[2]
        if (
            max(rL, rR) < (0.06 if abs(dl) < 0.3 else 0.08)
            and MIN_LEDGE_MM <= abs(dl) <= MAX_LEDGE_MM
            and abs(cR[1] - cL[1]) < 0.2
        ):
            sc_ = abs(dl) / (rL + rR + 0.03)
            if best_ is None or sc_ > best_[0]:
                best_ = (sc_, s0, cL[2], cR[2], tau, nu_, q0)
    return best_


def tan_ok(A_, B_):
    """True when two pieces meet tangentially (no real corner between them)."""

    def tg(P, end):
        sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        if end:
            i0, i1 = np.searchsorted(sl_, max(sl_[-1] - 6.0, 0)), np.searchsorted(sl_, max(sl_[-1] - 2.5, 0.5))
        else:
            i0, i1 = np.searchsorted(sl_, 2.5), np.searchsorted(sl_, 6.0)
        i1 = min(i1, len(P) - 1)
        i0 = min(i0, i1 - 1)
        v = P[i1] - P[i0]
        return v / max(np.hypot(*v), 1e-9)

    return abs(turn(tg(A_["pts"], True), tg(B_["pts"], False))) < 15


def is_inside(pt, poly):
    """Even-odd point-in-polygon test (same rule as the contour editor)."""
    x, y = float(pt[0]), float(pt[1])
    xs, ys = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (y2 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = xs + (y - ys) * (x2 - xs) / (y2 - ys)
    return bool(np.count_nonzero(cond & (x < xi)) % 2)


def _outward_sign(xy, sgn, poly):
    """Sign making ``[ty, -tx] * sgn`` point away from the measured contour.

    One probe at 0.4 mm can jump across a thin horn (<0.8 mm) and read the far wall,
    so sample three points along the curve and start with a shorter offset.
    """
    if poly is None or len(poly) < 3 or len(xy) < 3:
        return sgn
    tg = np.gradient(xy, axis=0)
    tg /= np.maximum(np.hypot(*tg.T), 1e-9)[:, None]
    nrm = np.c_[tg[:, 1], -tg[:, 0]] * sgn
    idx = [int(round(f * (len(xy) - 1))) for f in (0.25, 0.5, 0.75)]
    for off in (0.15, 0.35):
        votes = [is_inside(xy[i] + nrm[i] * off, poly) for i in idx]
        if not any(votes):
            return sgn
        if all(votes):
            return -sgn
    return sgn if votes.count(False) >= votes.count(True) else -sgn


def make_curve(B_, sgn, OFF, d_in=None, d_out=None, poly=None, min_unique=4):
    """Smooth a curve run with a cubic spline and shift it by the outward offset OFF.

    ``poly`` (the measured face contour in mm) lets the offset orient itself by probing,
    which keeps thin horns correct where the polygon winding alone is unreliable.
    """
    P = np.asarray(B_["pts"], float).reshape(-1, 2)
    if len(P) > 1:
        # splprep rejects repeated points; drop consecutive duplicates first
        P = P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-6]]
    if len(P) < min_unique:
        return None
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    Lc = sl[-1]
    tt = np.arange(0, Lc, 0.15)
    Q = np.c_[np.interp(tt, sl, P[:, 0]), np.interp(tt, sl, P[:, 1])]
    if len(Q) >= 8:
        if Lc > 20 and not B_.get("arc"):
            # tiny jogs (<~0.5 mm, laser start/stop marks) on a long smooth arc are not shape: drop points far from a stiff smoothing spline
            t0_, _ = splprep([Q[:, 0], Q[:, 1]], s=len(Q) * 0.12**2, k=3)
            d0_ = np.array(splev(np.linspace(0, 1, 4000), t0_)).T
            rs_ = cKDTree(d0_).query(Q)[0]
            kp = rs_ < 0.2
            kp[:7] = True
            kp[-7:] = True
            if kp.sum() >= 8:
                Q = Q[kp]
        Qa = Q
        if d_in is not None:
            Qa = np.r_[Q[0] - d_in * 0.15 * np.arange(12, 0, -1)[:, None], Qa]
        if d_out is not None:
            Qa = np.r_[Qa, Q[-1] + d_out * 0.15 * np.arange(1, 13)[:, None]]
        tck, _ = splprep(
            [Qa[:, 0], Qa[:, 1]], s=len(Qa) * 0.01**2, k=3
        )  # stiffer spline: a loose fit rounds off sharp notch/step corners
        u = np.linspace(0, 1, 4000)
        xy = np.array(splev(u, tck)).T
        i0 = int(np.argmin(np.hypot(*(xy - Q[0]).T)))
        i1 = int(np.argmin(np.hypot(*(xy - Q[-1]).T)))
        if i1 > i0 + 5:
            xy = xy[i0 : i1 + 1]
        s2 = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        n2 = max(int(round(s2[-1] / 0.5)), 2)
        q = np.interp(np.linspace(0, s2[-1], n2 + 1), s2, np.arange(len(s2)))
        xy = xy[np.round(q).astype(int)]
    else:
        xy = P[[0, -1]]
    if abs(OFF) > 1e-6 and len(xy) > 2:
        tg = np.gradient(xy, axis=0)
        tg /= np.maximum(np.hypot(*tg.T), 1e-9)[:, None]
        xy = xy + OFF * np.c_[tg[:, 1], -tg[:, 0]] * _outward_sign(xy, sgn, poly)
    return xy


def fit_face_pieces(fid, C, OFF, say=None, kept_t=None):
    """Fit straight edges, curves, notches and ledges of one face; returns V/items/sgn/n."""
    if kept_t is None:
        kept_t = set()
    dp = cv2.approxPolyDP(C.astype(np.float32).reshape(-1, 1, 2), EPS, True)[:, 0, :]
    idx = np.sort(np.array([np.argmin(np.hypot(*(C - q).T)) for q in dp]))
    V = C[idx]
    n = len(V)
    area = 0.5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])
    sgn = 1 if area > 0 else -1
    edges = []
    for e in range(n):
        a = idx[e]
        b = idx[(e + 1) % n]
        pts = C[a : b + 1] if b > a else np.r_[C[a:], C[: b + 1]]
        chord = V[(e + 1) % n] - V[e]
        L = float(np.hypot(*chord))
        d0 = chord / max(L, 1e-9)
        ed = dict(v0=e, v1=(e + 1) % n, pts=pts, len=L, t="S", fit=False, axis=None)
        r_ = fit_edge(pts, sgn, d0, L, OFF)
        if r_:
            ed.update(r_)
        else:
            ed["t"] = "C"
        edges.append(ed)
    for e in range(
        n
    ):  # stair step: a short edge between two parallel axis edges must be axis-perpendicular too (right angles), even if the scan makes it slightly slanted
        ed = edges[e]
        pe, ne = edges[e - 1], edges[(e + 1) % n]
        if (
            ed["t"] == "S"
            and not ed.get("axis")
            and ed["len"] <= 12
            and pe["t"] == "S"
            and ne["t"] == "S"
            and pe.get("axis")
            and pe.get("axis") == ne.get("axis")
        ):
            want = "H" if pe["axis"] == "V" else "V"
            vv = ed["pts"][-1] - ed["pts"][0]
            th = math.degrees(math.atan2(vv[1], vv[0]))
            dv_ = abs(((th + 90) % 180) - 90) if want == "H" else abs((th % 180) - 90)
            if dv_ < 14:
                r2 = fit_edge(ed["pts"], sgn, ed["pts"][-1] - ed["pts"][0], ed["len"], OFF, force=want)
                if r2:
                    ed.update(r2)
                    say(
                        "face %d: stair step %.1f mm snapped to a right angle (was %.0f deg off-axis)"
                        % (fid, ed["len"], dv_)
                    )
    items = []
    st = next((k for k in range(n) if edges[k]["t"] != "C"), 0)
    order = [edges[(st + k) % n] for k in range(n)]
    cur = None
    for ed in order:
        if ed["t"] == "C":
            if cur is not None and cur["t"] == "C" and smooth_join(cur["pts"], ed["pts"]):
                cur["pts"] = np.r_[cur["pts"], ed["pts"][1:]]
                cur["v1"] = ed["v1"]
            else:
                cur = dict(ed)
                items.append(cur)
        else:
            items.append(ed)
            cur = ed
    nunion = 0
    ch = True
    while ch and len(items) > 3:
        ch = False
        for k in range(len(items)):
            a_, b_ = items[k], items[(k + 1) % len(items)]
            if a_ is b_ or (a_.get("axis") and a_.get("axis") == b_.get("axis")):
                continue
            U = np.r_[a_["pts"], b_["pts"][1:]]
            Lu = float(np.hypot(*(U[-1] - U[0])))
            if Lu < 4 or Lu > 80:
                continue
            r_ = fit_edge(U, sgn, (U[-1] - U[0]) / Lu, Lu, OFF)
            if (
                r_
                and r_["axis"]
                and r_["dev"] < 0.25
                and min(a_["len"], b_["len"]) >= 2.0
                and np.max(
                    np.abs(
                        (U - r_["c"] if False else U - U.mean(0)) @ np.array([-r_["d"][1], r_["d"][0]])
                        - np.median((U - U.mean(0)) @ np.array([-r_["d"][1], r_["d"][0]]))
                    )
                )
                < 0.5
            ):
                a_["pts"] = U
                a_["v1"] = b_["v1"]
                a_["len"] = Lu
                a_["t"] = "S"
                a_.update(r_)
                j_ = (k + 1) % len(items)
                items.pop(j_)
                nunion += 1
                ch = True
                break
    if nunion:
        say("face %d: %d broken pieces merged into straight axis-parallel edges" % (fid, nunion))

    def cand(i):
        return i["t"] == "S" and i.get("axis") is None and 1.0 <= i["len"] <= 60

    def chordof(i):
        v = V[i["v1"]] - V[i["v0"]]
        return v / max(np.hypot(*v), 1e-9)

    # a nearly-horizontal/vertical piece that continues tangentially between two curved pieces is part of the curve, not a straight edge
    nconv = 0
    chg = True
    while chg:
        chg = False
        mc = len(items)
        for k in range(mc):
            c_, p_, n_ = items[k], items[k - 1], items[(k + 1) % mc]
            if (
                c_["t"] == "S"
                and c_.get("fit")
                and 1.0 <= c_["len"] <= 40
                and not p_.get("axis")
                and not n_.get("axis")
                and p_ is not n_
            ):
                if abs(turn(chordof(p_), chordof(c_))) < 25 and abs(turn(chordof(c_), chordof(n_))) < 25:
                    c_.update(t="C", fit=False, axis=None)
                    nconv += 1
                    chg = True
    if nconv:
        say("face %d: %d almost-straight pieces inside smooth curves returned to the curve" % (fid, nconv))
    m0 = len(items)
    st = next((k for k in range(m0) if not cand(items[k])), None)
    if st is not None:
        seq = [items[(st + k) % m0] for k in range(m0)]
        outl = []
        k = 0
        while k < m0:
            if cand(seq[k]):
                j = k
                sg = None
                while j + 1 < m0 and cand(seq[j + 1]):
                    t_ = turn(chordof(seq[j]), chordof(seq[j + 1]))
                    if not (1.0 <= abs(t_) <= 35):
                        break
                    if abs(t_) > 12 and sg is not None and np.sign(t_) != sg:
                        break
                    if abs(t_) > 12:
                        sg = np.sign(t_)
                    elif sg is None:
                        sg = np.sign(t_)
                    j += 1
                if j - k + 1 >= 3:
                    pts = seq[k]["pts"]
                    for q in range(k + 1, j + 1):
                        pts = np.r_[pts, seq[q]["pts"][1:]]
                    outl.append(dict(t="C", v0=seq[k]["v0"], v1=seq[j]["v1"], pts=pts, len=0, fit=False, axis=None))
                    k = j + 1
                    continue
            outl.append(seq[k])
            k += 1
        mer = []
        for it_ in outl:
            if mer and mer[-1]["t"] == "C" and it_["t"] == "C":
                mer[-1]["pts"] = np.r_[mer[-1]["pts"], it_["pts"][1:]]
                mer[-1]["v1"] = it_["v1"]
            else:
                mer.append(it_)
        items = mer
    # fake staircase / tooth on a slanted line: DP + axis snapping turns a gently slanted straight line (4-20 deg) into H/V/H pieces, and a small stop-tooth sitting on it into a flat
    # step. If the raw points of such a run stay within 1 mm of ONE straight chord, trace them faithfully (polyline, eps 0.1 mm) instead of inventing axis steps.
    items, nun_, newV_ = unstair(items, len(V), sgn, OFF)
    if newV_:
        V = np.vstack([np.asarray(V), np.array(newV_)])
    if nun_:
        say(
            "face %d: %d slanted runs (fake staircase / small tooth) traced faithfully instead of axis steps"
            % (fid, nun_)
        )
    # stop-teeth inside smooth curve chains (v9 logic): the spline fit would flatten a sharp ~0.5-1 mm tooth sitting on a curve/slanted run. Find sharp apexes of the raw DP polygon of the
    # chain (sag > 0.35 mm from the chord of the neighbours, short legs) and trace +-2.5 mm around them faithfully (raw pieces, polyline eps 0.10); the rest stays a smooth curve.
    if __import__("os").environ.get("DBGT") and fid == 24:
        for q_, x_ in enumerate(items):
            for tgt in ((65.9, -144.7), (65.2, -252.4)):
                dd_ = np.hypot(*(x_["pts"] - tgt).T).min()
                if dd_ < 1.0:
                    say(
                        "DBGT item %d %s n=%d raw=%s dist %.2f to %s"
                        % (q_, x_["t"], len(x_["pts"]), x_.get("raw"), dd_, tgt)
                    )
    items, ntk_, newV2_ = tooth_split(items, len(V), say=say)
    if newV2_:
        V = np.vstack([np.asarray(V), np.array(newV2_)])
    if ntk_:
        say("face %d: %d stop-teeth on curves kept as faithful raw pieces" % (fid, ntk_))
    # axis rescue: a short curve/slanted piece squeezed between two axis-aligned neighbours is almost surely a straight axis edge that the scan distorted
    # (gap in the laser line, shadow, slightly tilted tread) -> force it onto the axis (perpendicular step, collinear bridge or corner leg)
    nres = axis_rescue(items, sgn, OFF, fid, kept_t, say=say)
    if nres:
        say("face %d: %d short slanted/curved pieces between axis edges forced onto the axis" % (fid, nres))
    # small circular notches / round ends (e.g. a 4.2 mm round cut into an edge): a run of short pieces that fits one circle
    nI = len(items)
    small = [plen(it_["pts"]) <= 3.5 for it_ in items]
    narc = 0
    if nI > 4 and not all(small):
        s0 = next(k for k in range(nI) if not small[k])
        order_ = [(s0 + k) % nI for k in range(nI)]
        newit = []
        k = 0
        while k < nI:
            if not small[order_[k]]:
                newit.append(items[order_[k]])
                k += 1
                continue
            j = k
            while j + 1 < nI and small[order_[j + 1]]:
                j += 1
            run = [items[order_[q]] for q in range(k, j + 1)]
            head = []
            tail = []
            arc_it = None
            while len(run) >= 3:
                P_ = np.concatenate([r_["pts"] if q == 0 else r_["pts"][1:] for q, r_ in enumerate(run)])
                c_, r_ = kasa_circle(P_)
                res = np.abs(np.hypot(*(P_ - c_).T) - r_)
                if 0.8 <= r_ <= 3.2 and pct(res, 95) < 0.20:
                    ang_ = np.unwrap(np.arctan2(P_[:, 1] - c_[1], P_[:, 0] - c_[0]))
                    span = abs(math.degrees(ang_[-1] - ang_[0]))
                    mono = bool(np.all(np.diff(ang_) * np.sign(ang_[-1] - ang_[0]) > -0.05))
                    if span >= 100 and mono:
                        r2 = round(r_ / 0.05) * 0.05
                        na = max(int(abs(ang_[-1] - ang_[0]) * r2 / 0.2), 4)
                        aa = np.linspace(ang_[0], ang_[-1], na + 1)
                        arcp = np.c_[c_[0] + r2 * np.cos(aa), c_[1] + r2 * np.sin(aa)]
                        arc_it = dict(
                            t="C",
                            v0=run[0]["v0"],
                            v1=run[-1]["v1"],
                            pts=arcp,
                            len=0,
                            fit=False,
                            axis=None,
                            arc=True,
                            cen=np.array(c_, float),
                            rad=float(r2),
                        )
                        narc += 1
                        say(
                            "face %d: circular notch R=%.2f mm, %.0f deg, centre (%.2f, %.2f), fit 95%% %.3f mm"
                            % (fid, r2, span, c_[0], c_[1], pct(res, 95))
                        )
                        break
                e0 = float(np.max(np.abs(np.hypot(*(run[0]["pts"] - c_).T) - r_)))
                e1 = float(np.max(np.abs(np.hypot(*(run[-1]["pts"] - c_).T) - r_)))
                if e0 >= e1:
                    head.append(run.pop(0))
                else:
                    tail.append(run.pop())
            newit.extend(head)
            newit.extend([arc_it] if arc_it is not None else run)
            newit.extend(tail[::-1])
            k = j + 1
        if narc:
            items = newit
    # rough-arc fix: a chain of >=2 consecutive non-axis pieces (curve fragments and short tilted 'straights') is one smooth curve unless it has a real corner
    Vx = [v for v in V]
    mI = len(items)

    def isn(i):
        return (i["t"] == "C" or (i["t"] == "S" and i.get("axis") is None)) and not i.get("arc") and not i.get("raw")

    if mI > 3 and not all(isn(i) for i in items):
        s0 = next(k for k in range(mI) if not isn(items[k]))
        seq = [items[(s0 + k) % mI] for k in range(mI)]
        res_ = []
        k = 0
        nrm_ = 0
        while k < mI:
            if not isn(seq[k]):
                res_.append(seq[k])
                k += 1
                continue
            j = k
            while j + 1 < mI and isn(seq[j + 1]):
                j += 1
            run = seq[k : j + 1]
            k = j + 1
            if len(run) < 2:
                res_.extend(run)
                continue
            P_ = np.concatenate([r_["pts"] if q == 0 else r_["pts"][1:] for q, r_ in enumerate(run)])
            sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P_, axis=0).T))]
            if sl_[-1] < 3.0:
                res_.extend(run)
                continue
            tt_ = np.arange(0, sl_[-1], 0.2)
            Q_ = np.c_[np.interp(tt_, sl_, P_[:, 0]), np.interp(tt_, sl_, P_[:, 1])]
            Wn = 10
            nq = len(Q_)
            cut = []
            if nq > 2 * Wn + 2:
                tn = np.zeros(nq)
                for q in range(Wn, nq - Wn):
                    v1 = Q_[q] - Q_[q - Wn]
                    v2 = Q_[q + Wn] - Q_[q]
                    tn[q] = abs(turn(v1 / max(np.hypot(*v1), 1e-9), v2 / max(np.hypot(*v2), 1e-9)))
                for q in range(Wn, nq - Wn):
                    if tn[q] > 40 and tn[q] == tn[max(q - Wn, 0) : q + Wn + 1].max() and (not cut or q - cut[-1] > Wn):
                        cut.append(q)
            bounds = [0] + cut + [nq - 1]
            subs = []
            for a_, b_ in zip(bounds[:-1], bounds[1:]):
                sub = Q_[a_ : b_ + 1]
                if len(sub) >= 2:
                    subs.append(sub)
            for si, sub in enumerate(subs):
                pts_ = sub.copy()
                pts_[0] = P_[0] if si == 0 else pts_[0]
                pts_[-1] = P_[-1] if si == len(subs) - 1 else pts_[-1]
                v0_ = run[0]["v0"] if si == 0 else len(Vx)
                if si > 0:
                    Vx.append(pts_[0].copy())
                v1_ = run[-1]["v1"] if si == len(subs) - 1 else len(Vx)
                Ls_ = float(np.hypot(*(pts_[-1] - pts_[0])))
                r2_ = fit_edge(pts_, sgn, (pts_[-1] - pts_[0]) / max(Ls_, 1e-9), Ls_, OFF) if Ls_ >= 1.0 else None
                if r2_ is not None and r2_["dev"] < 0.12 and not r2_["axis"]:
                    it_ = dict(t="S", v0=v0_, v1=v1_, pts=pts_, len=Ls_, fit=True, axis=None)
                    it_.update(r2_)
                else:
                    it_ = dict(t="C", v0=v0_, v1=v1_, pts=pts_, len=0, fit=False, axis=None)
                res_.append(it_)
            nrm_ += 1
        if nrm_:
            items = res_
            V = np.array(Vx)
            say("face %d: %d chains of curve fragments re-fitted as smooth curves" % (fid, nrm_))
        if nrm_:
            nres2 = axis_rescue(items, sgn, OFF, fid, kept_t, say=say)
            if nres2:
                say("face %d: %d more pieces forced onto the axis after curve merge" % (fid, nres2))
    # stop ledges: a small (0.35-1.0 mm) lateral offset in an otherwise smooth wall is a real feature (a stop when the part is inserted into a slot), keep it as a crisp step
    # a short piece (<2.5 mm) between two walls that are offset sideways by 0.25-1 mm is the stop ledge itself: make it a square step (perpendicular to the wall)
    for k in range(len(items)):
        sI, A_, B_ = items[k], items[k - 1], items[(k + 1) % len(items)]
        if not (
            sI["t"] == "S"
            and not sI.get("arc")
            and len(sI["pts"]) >= 2
            and float(np.sum(np.hypot(*np.diff(sI["pts"], axis=0).T))) <= 12.0
        ):
            continue
        plen_ = float(np.sum(np.hypot(*np.diff(sI["pts"], axis=0).T)))
        if (
            sI.get("axis")
            and sI.get("fit")
            and sI["len"] > 0.8
            and (A_.get("axis") == sI["axis"] or B_.get("axis") == sI["axis"])
        ):
            continue
        walls = [x for x in (A_, B_) if x["t"] == "S" and x.get("axis") and x.get("fit")]
        if not walls:
            continue
        X = walls[0]["axis"]
        if len(walls) == 2 and walls[1]["axis"] != X:
            continue
        if len(walls) == 1 and (A_ if walls[0] is B_ else B_)["t"] != "C":
            continue
        if A_ is B_:
            continue

        def lat(x_, end_):  # lateral coordinate (x for V walls, y for H walls) of an item end
            p_ = x_["pts"][-1] if end_ else x_["pts"][0]
            return p_[0] if X == "V" else p_[1]

        la = walls[0]["coord"] if A_ is walls[0] else lat(A_, True)
        lb = walls[-1]["coord"] if (B_ is walls[-1]) else lat(B_, False)
        if len(walls) == 2:
            la, lb = A_["coord"], B_["coord"]
        off_ = abs(lb - la)
        vv_ = sI["pts"][-1] - sI["pts"][0]
        th_ = math.degrees(math.atan2(vv_[1], vv_[0]))
        tilt_ = abs(((th_ + 90) % 180) - 90) if X == "V" else abs((th_ % 180) - 90)
        stair_ = len(walls) == 2 and off_ > 1.0 and sI.get("axis") is None and tilt_ < 5
        if not (is_stop_ledge(off_, plen_) or stair_):
            continue
        want = "H" if X == "V" else "V"
        P_ = sI["pts"]
        mid = float(np.median(P_[:, 1] if want == "H" else P_[:, 0]))
        sg_ = 1.0 if lb > la else -1.0
        dd = np.array([sg_, 0.0]) if want == "H" else np.array([0.0, sg_])
        nout = np.array([dd[1], -dd[0]]) * sgn
        cc = mid + OFF * np.sign(nout[1 if want == "H" else 0])
        sI.update(t="S", fit=True, axis=want, coord=float(cc), d=dd, dev=0.1, len=float(off_), ledge=True)
        sI["c"] = np.array([0.0, cc]) if want == "H" else np.array([cc, 0.0])
        say("face %d: stop ledge %.2f mm (slanted piece) made a square step" % (fid, off_))
    nled = 0
    ch_ = True
    guard = 0
    while ch_ and guard < 12:
        ch_ = False
        guard += 1
        for k in range(len(items)):
            it_ = items[k]
            if it_.get("arc") or it_["t"] not in ("S", "C") or it_.get("ledge"):
                continue
            if it_["t"] == "S" and not it_.get("fit"):
                continue
            lg = find_ledge(it_["pts"])
            if lg is None:
                continue
            sc_, s0, LA, LB, tau, nu_, q0 = lg
            P = it_["pts"]
            sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
            tq = np.arange(0, sl_[-1], 0.05)
            Q = np.c_[np.interp(tq, sl_, P[:, 0]), np.interp(tq, sl_, P[:, 1])]
            Apts = Q[tq < s0 - 0.2]
            Bpts = Q[tq > s0 + 0.2]
            pA = q0 + nu_ * LA
            pB = q0 + nu_ * LB
            iA = len(Vx)
            Vx.append(pA.copy())
            iB = len(Vx)
            Vx.append(pB.copy())
            if it_["t"] == "S":
                LAl = float(np.hypot(*(Apts[-1] - Apts[0])))
                LBl = float(np.hypot(*(Bpts[-1] - Bpts[0])))
                rA = fit_edge(Apts, sgn, tau, LAl, OFF)
                rB = fit_edge(Bpts, sgn, tau, LBl, OFF)
                if rA is None or rB is None:
                    Vx.pop()
                    Vx.pop()
                    continue
                IA = dict(t="S", v0=it_["v0"], v1=iA, pts=Apts, len=LAl, fit=True, axis=None, ledge=True)
                IA.update(rA)
                IB = dict(t="S", v0=iB, v1=it_["v1"], pts=Bpts, len=LBl, fit=True, axis=None, ledge=True)
                IB.update(rB)
            else:
                IA = dict(t="C", v0=it_["v0"], v1=iA, pts=Apts, len=0, fit=False, axis=None, ledge=True)
                IB = dict(t="C", v0=iB, v1=it_["v1"], pts=Bpts, len=0, fit=False, axis=None, ledge=True)
            dstep = nu_ * (1 if LB > LA else -1)
            c0 = q0 + nu_ * (LA + LB) / 2
            nout = np.array([dstep[1], -dstep[0]]) * sgn
            IS = dict(
                t="S", v0=iA, v1=iB, pts=np.array([pA, pB]), len=abs(LB - LA), fit=True, dev=0.0, axis=None, ledge=True
            )
            thS = math.degrees(math.atan2(dstep[1], dstep[0]))
            if abs(((thS + 90) % 180) - 90) < 3.5:
                IS.update(
                    axis="H", coord=float(c0[1]) + OFF * np.sign(nout[1]), d=np.array([np.sign(dstep[0]), 0.0]), c=c0
                )
            elif abs((thS % 180) - 90) < 3.5:
                IS.update(
                    axis="V", coord=float(c0[0]) + OFF * np.sign(nout[0]), d=np.array([0.0, np.sign(dstep[1])]), c=c0
                )
            else:
                IS.update(c=c0 + OFF * nout, d=dstep)
            items[k : k + 1] = [IA, IS, IB]
            nled += 1
            ch_ = True
            say("face %d: stop ledge %.2f mm kept as a square step" % (fid, abs(LB - LA)))
            break
    # junction ledges: the offset sits exactly where a curve meets a wall (no separate short piece) -> look across the junction
    k = 0
    while k < len(items):
        A_, B_ = items[k], items[(k + 1) % len(items)]
        ok_ = (
            A_ is not B_
            and not A_.get("arc")
            and not B_.get("arc")
            and not A_.get("ledge")
            and not B_.get("ledge")
            and A_["t"] in ("S", "C")
            and B_["t"] in ("S", "C")
            and (A_["t"] == "C" or B_["t"] == "C")
            and len(A_["pts"]) > 3
            and len(B_["pts"]) > 3
            and tan_ok(A_, B_)
        )
        if ok_:

            def tail(P, L_, end):
                sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                return P[sl_ >= sl_[-1] - L_] if end else P[sl_ <= L_]

            TA, TB = tail(A_["pts"], 7.0, True), tail(B_["pts"], 7.0, False)
            lenA = float(np.sum(np.hypot(*np.diff(TA, axis=0).T)))
            lg = find_ledge(np.r_[TA, TB[1:]])
            if __import__("os").environ.get("DBGJ") and fid == int(__import__("os").environ["DBGJ"]):
                say(
                    "DBGJ junction %d %s/%s at %s lenA %.1f lg %s"
                    % (
                        k,
                        A_["t"],
                        B_["t"],
                        np.round(A_["pts"][-1], 1),
                        lenA,
                        None if lg is None else (round(lg[1], 1), round(lg[2], 2), round(lg[3], 2)),
                    )
                )
            if lg is not None and abs(lg[1] - lenA) < 2.5:
                sc_, s0, LA, LB, tau, nu_, q0 = lg
                sgm = 1 if LB > LA else -1
                # cut the pieces back to the ledge zone
                cutA = s0 - 0.2 - lenA  # >0 : ledge lies inside B
                if cutA < 0:
                    P = A_["pts"]
                    sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                    A_["pts"] = P[sl_ <= sl_[-1] + cutA]
                P = B_["pts"]
                sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                startB = max(s0 + 0.2 - lenA, 0.0)
                B_["pts"] = P[sl_ >= startB]
                if len(A_["pts"]) > 3 and len(B_["pts"]) > 3:
                    pA = q0 + nu_ * LA
                    pB = q0 + nu_ * LB
                    iA = len(Vx)
                    Vx.append(pA.copy())
                    iB = len(Vx)
                    Vx.append(pB.copy())
                    dstep = nu_ * sgm
                    c0 = q0 + nu_ * (LA + LB) / 2
                    nout = np.array([dstep[1], -dstep[0]]) * sgn
                    IS = dict(
                        t="S",
                        v0=iA,
                        v1=iB,
                        pts=np.array([pA, pB]),
                        len=abs(LB - LA),
                        fit=True,
                        dev=0.0,
                        axis=None,
                        ledge=True,
                    )
                    thS = math.degrees(math.atan2(dstep[1], dstep[0]))
                    if abs(((thS + 90) % 180) - 90) < 3.5:
                        IS.update(
                            axis="H",
                            coord=float(c0[1]) + OFF * np.sign(nout[1]),
                            d=np.array([np.sign(dstep[0]), 0.0]),
                            c=c0,
                        )
                    elif abs((thS % 180) - 90) < 3.5:
                        IS.update(
                            axis="V",
                            coord=float(c0[0]) + OFF * np.sign(nout[0]),
                            d=np.array([0.0, np.sign(dstep[1])]),
                            c=c0,
                        )
                    else:
                        IS.update(c=c0 + OFF * nout, d=dstep)
                    A_["v1"] = iA
                    B_["v0"] = iB
                    items.insert(k + 1, IS)
                    nled += 1
                    say("face %d: junction stop ledge %.2f mm kept as a square step" % (fid, abs(LB - LA)))
                    k += 1
        k += 1
    if nled:
        V = np.array(Vx)
    return dict(V=V, items=items, sgn=sgn, n=n)
