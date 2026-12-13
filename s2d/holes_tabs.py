"""Stage B helpers for holes, tabs and per-face verification.

The routines here operate on the stage-A payload and on plain arrays/closures, so the
engine can keep its public surface while the logic stays unit-testable without tkinter.
Every threshold and format string is preserved from the original ``scan2dxf.main``.
"""

import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

from s2d.geom import band_edge, pct

HOLE_Q = float(os.environ.get('HOLE_Q', '0.2'))


def extract_holes(g, SC, faces, pxc, to_mm, say=None):
    """Through-windows: smooth, texture-free regions inside parts, measured on the scan."""
    log = print if say is None else say
    gf = g.astype(np.float32)
    hp = gf - cv2.GaussianBlur(gf, (0, 0), 2.0)
    en = np.sqrt(cv2.blur(hp * hp, (21, 21)))
    hm = (en < 1.4).astype(np.uint8)
    hm = cv2.morphologyEx(hm, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    n, _labels, hst, hce = cv2.connectedComponentsWithStats(hm, connectivity=8)
    holes = []
    for i in range(1, n):
        x, y, w, h, a = hst[i]
        if a < 6 * SC ** 2 or w > 1200 or h > 1200:
            continue
        cx, cy = hce[i]
        fid = next((fc['id'] for fc in faces
                    if cv2.pointPolygonTest(pxc[fc['id']].astype(np.float32), (float(cx), float(cy)), False) > 0), None)
        if fid is None:
            continue
        # true hole edge = outer edge of the grey area INCLUDING its shadow band, found from brightness
        # profiles across each side
        ed_ = {}

        def prof(side):
            o = np.arange(-int(1.6 * SC), int(2.6 * SC))
            if side in ('L', 'R'):
                r0, r1 = int(y + 0.25 * h), int(y + 0.75 * h)
                xs = (x + 6 - o) if side == 'L' else (x + w - 7 + o)
                return o, np.median(gf[r0:r1][:, np.clip(xs, 0, gf.shape[1] - 1)], axis=0)
            c0, c1 = int(x + 0.25 * w), int(x + 0.75 * w)
            ys_ = (y + 6 - o) if side == 'T' else (y + h - 7 + o)
            return o, np.median(gf[np.clip(ys_, 0, gf.shape[0] - 1)][:, c0:c1], axis=1)

        for side in 'LRTB':
            o, pf = prof(side)
            pf = cv2.blur(pf.reshape(-1, 1), (1, 5)).ravel()
            Iin = np.median(pf[(o >= -int(1.4 * SC)) & (o <= -int(0.8 * SC))])
            Wd = np.median(pf[o >= int(1.9 * SC)])
            win = (o >= -int(1.5 * SC)) & (o <= int(1.9 * SC))
            m_ = pf[win].min()
            if m_ < Wd - 60:   # shadow band (visible far wall of the hole): caliper edge lies inside it,
                # at BAND_F of its half-depth thickness
                ed_[side] = band_edge(o, win, pf, Iin, m_)
                continue
            elif m_ < Wd - 25:
                sel = np.where((o >= -int(1.5 * SC)) & (o <= int(0.8 * SC)) & (pf < Wd - 20))[0]
            elif Iin < Wd - 12:
                sel = np.where(win & (pf < (Iin + Wd) / 2))[0]
            else:
                sel = []
            ed_[side] = int(o[sel.max()] + 1) if len(sel) else 6
        px_ = {'L': x + 6 - ed_['L'], 'R': x + w - 7 + ed_['R'], 'T': y + 6 - ed_['T'], 'B': y + h - 7 + ed_['B']}
        cn = to_mm(np.array([[px_['L'], px_['T']], [px_['R'], px_['T']],
                             [px_['R'], px_['B']], [px_['L'], px_['B']]], float))
        x0, y0 = cn.min(0)
        x1, y1 = cn.max(0)
        holes.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        log('hole in face %d: %.2f x %.2f mm at (%.2f, %.2f)' % (fid, x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2))
    return holes


def extract_tabs(g, faces, A, to_mm, to_px, say=None):
    """Places where the burnt line is missing: short uncut bridges (tabs) and long gaps."""
    log = print if say is None else say
    k_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    d = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k_).astype(np.int16) - g.astype(np.int16)
    dm = cv2.dilate(d.astype(np.uint8).clip(0, 255), np.ones((19, 19), np.uint8))
    tabs = []
    longgaps = []
    for fc in faces:
        P = fc['poly']
        closed = np.r_[P, P[:1]]
        sl = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
        tt = np.arange(0, sl[-1], 0.1)
        S = np.c_[np.interp(tt, sl, closed[:, 0]), np.interp(tt, sl, closed[:, 1])]
        px = to_px(S)
        xi = np.clip(np.round(px[:, 0]).astype(int), 0, g.shape[1] - 1)
        yi = np.clip(np.round(px[:, 1]).astype(int), 0, g.shape[0] - 1)
        miss = dm[yi, xi] < 35
        k = 0
        nn = len(miss)
        while k < nn:
            if miss[k]:
                j = k
                while j + 1 < nn and miss[j + 1]:
                    j += 1
                ln = (j - k + 1) * 0.1
                if ln >= 0.35:
                    (tabs if ln <= 2.6 else longgaps).append((fc['id'], S[k], S[j], ln, S[(k + j) // 2]))
                k = j + 1
            else:
                k += 1
    for gp in A['gaps']:
        if not (0.35 <= gp['mm'] <= 2.6):
            continue
        a_, b_ = to_mm(np.array([gp['p0'][0], gp['p0'][1]], float))[0], to_mm(np.array([gp['p1'][0], gp['p1'][1]], float))[0]
        mid = (a_ + b_) / 2
        if any(np.hypot(*(mid - t[4])) < 2.0 for t in tabs):
            continue
        best = None
        for fc in faces:
            dd = np.hypot(*(fc['poly'] - mid).T).min()
            if best is None or dd < best[0]:
                best = (dd, fc['id'])
        if best is None or best[0] > 1.0:
            continue   # a tab must sit on a part contour
        tabs.append((best[1], a_, b_, float(gp['mm']), mid))
    # limit: a few tabs per part (enough to hold it, not a perforation): keep up to 4 per part,
    # spread along the contour, prefer 0.8-1.6 mm
    keep = []
    for fid in sorted(set(t[0] for t in tabs)):
        ts = sorted([t for t in tabs if t[0] == fid], key=lambda t: abs(t[3] - 1.2))
        ch = []
        for t in ts:
            if all(np.hypot(*(t[4] - c[4])) > 12.0 for c in ch):
                ch.append(t)
            if len(ch) >= 4:
                break
        keep += ch
    tabs = keep
    if A.get('mode') == 'silhouette':
        tabs = []
        longgaps = []     # no burnt line, no uncut bridges
    log('tabs (uncut bridges 0.35-2.6 mm): %d, widths mm: %s' % (len(tabs), np.round(sorted(t[3] for t in tabs), 2).tolist()))
    log('longer unlit stretches (>2.6 mm, for review): %d %s' % (len(longgaps), [(t[0], np.round(t[4], 1).tolist(), round(t[3], 1)) for t in longgaps]))
    return tabs, longgaps


def verify_faces(faces, A, R, to_px, SC, Y0, say=None):
    """Per-face perimeter and distance from the fitted contour to the stage-A skeleton."""
    log = print if say is None else say
    sk = A['bridged']
    ys, xs = np.nonzero(sk)
    tree = cKDTree(np.c_[xs, ys + Y0])
    for fc in faces:
        P = R(fc['poly'])
        closed = np.r_[P, P[:1]]
        sl = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
        tt = np.arange(0, sl[-1], 0.2)
        S = np.c_[np.interp(tt, sl, closed[:, 0]), np.interp(tt, sl, closed[:, 1])]
        dd, _ = tree.query(to_px(S))
        dd = dd / SC
        log('face %d: perimeter %.0f mm, deviation from scan line: median %.2f, 95%% %.2f, max %.2f mm' % (fc['id'], sl[-1], np.median(dd), pct(dd, 95), dd.max()))
