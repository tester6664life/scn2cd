"""Calibration, reference crosses, sheet box and burnt-line edge offset for the scan2dxf engine.

Everything here works on plain arrays and paths, so the module can be imported and
unit-tested without tkinter, a display or the engine's module-level state.
"""

import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from s2d.dxf_io import imread_u


def load(path):
    """Read a scan as grayscale and normalise scanner brightness to a 255 paper white."""
    g = imread_u(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit('cannot read image: %s' % path)
    # Bring the white of the reference paper (top strip) to 255. Ordinary scans (white = 255) are untouched.
    W = float(np.percentile(g[:550], 90))
    if 120 < W < 250:
        print('paper white %.0f -> 255 (brightness normalised)' % W)
        g = np.clip(g.astype(np.float32) * (255.0 / W), 0, 255).astype(np.uint8)
    return g


def refine_cross(g, cx, cy, half=110):
    """Sub-pixel centre of one plus-shaped reference mark from its arm centroids."""
    x0, y0 = int(cx) - half, int(cy) - half
    reg = 255.0 - g[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.float32)
    reg[reg < 12] = 0
    cols, rows = reg.sum(0), reg.sum(1)
    vx, hy = int(np.argmax(cols)), int(np.argmax(rows))
    xs, ys = [], []
    for r in range(reg.shape[0]):
        if abs(r - hy) > 15:
            row = reg[r, max(vx - 8, 0):vx + 9]
            if row.sum() > 20:
                xs.append((row * np.arange(max(vx - 8, 0), vx + 9)).sum() / row.sum())
    for c in range(reg.shape[1]):
        if abs(c - vx) > 15:
            col = reg[max(hy - 8, 0):hy + 9, c]
            if col.sum() > 20:
                ys.append((col * np.arange(max(hy - 8, 0), hy + 9)).sum() / col.sum())
    return np.array([np.mean(xs) + x0, np.mean(ys) + y0])


def find_crosses(g, strip=600):
    """The two reference crosses in the top strip, left to right."""
    dk_ = 255 - g[:strip].astype(np.int16)
    thr_ = int(min(20, max(8, 0.3 * np.percentile(dk_, 99.99))))
    s = dk_ > thr_
    s = cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(s, connectivity=8)
    c = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 80 <= w <= 200 and 80 <= h <= 200 and a / (w * h) < 0.3 and 0.7 < w / h < 1.4:
            c.append(ce[i])
    c.sort(key=lambda p: p[0])
    if len(c) < 2:
        raise SystemExit('cross marks not found: %d candidates' % len(c))
    if len(c) > 2:
        c = [c[0], c[-1]]
    return [refine_cross(g, *p) for p in c]


def sheet_box(g):
    """Bounding box of the wood-grey sheet in full-resolution pixels."""
    b = cv2.blur(g[::8, ::8], (7, 7))
    wood = ((b > 190) & (b < 243)).astype(np.uint8)
    wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(wood)
    i = 1 + np.argmax(st[1:, 4])
    x, y, w, h, a = st[i]
    return x * 8, y * 8, (x + w) * 8, (y + h) * 8


def inner_edge_offset(g, pxc, SC, X0, M, minL_mm=12.0):
    """Median offset (mm, + = away from the part) of the half-max crossing on the part side of the burnt line,
    measured against the pixel contour pxc along local normals of its long straight stretches. None if unreliable."""
    gf = g.astype(np.float32)
    offs = np.arange(-1.4, 1.4001, 0.05)
    res = []
    for fid, c in pxc.items():
        dp = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 4.0, True)[:, 0, :].astype(float)
        poly = c.astype(np.float32).reshape(-1, 1, 2)
        for p, q in zip(dp, np.roll(dp, -1, axis=0)):
            v = q - p
            L = np.hypot(*v)
            if L < minL_mm * SC:
                continue
            u = v / L
            n = np.array([u[1], -u[0]])
            mid = (p + q) / 2
            if cv2.pointPolygonTest(poly, (float(mid[0] + n[0] * 3), float(mid[1] + n[1] * 3)), False) > 0:
                n = -n    # n must point away from the part
            ts = np.linspace(0.2, 0.8, 40) * L
            # use the real contour points near this stretch (the skeleton bias differs from the chord)
            pts = p[None, :] + ts[:, None] * u[None, :]
            d = c[None, :, :] - pts[:, None, :]
            dist = np.hypot(d[..., 0], d[..., 1])
            j = dist.argmin(1)
            base = pts + n[None, :] * ((c[j] - pts) @ n)[:, None]      # snap the sample line onto the contour
            xs = base[:, None, 0] + offs[None, :] * SC * n[0]
            ys = base[:, None, 1] + offs[None, :] * SC * n[1]
            prof = map_coordinates(
                gf, [ys.ravel(), xs.ravel()], order=1, mode='nearest'
            ).reshape(len(pts), len(offs)).mean(0)
            plate = np.median(prof[offs < -0.8])
            lo = prof.min()
            if plate - lo < 40:
                continue
            lev = (plate + lo) / 2
            below = prof < lev
            if not below.any():
                continue
            i0 = int(np.argmax(below))
            if i0 == 0:
                continue
            res.append(offs[i0 - 1] + (lev - prof[i0 - 1]) * (offs[i0] - offs[i0 - 1]) / (prof[i0] - prof[i0 - 1]))
    if len(res) < 4:
        return None
    x = float(np.median(res))
    if abs(x) > 0.70:
        return None   # accept wider burnt grooves (~1.1 mm), reject implausible measurements
    return x


def find_crosses_any(g):
    """Two reference crosses anywhere on the page (any orientation of the ruler)."""
    dk = 255 - g.astype(np.int16)
    thr = int(min(20, max(8, 0.3 * np.percentile(dk[::2, ::2], 99.99))))
    s = cv2.morphologyEx((dk > thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(s, connectivity=8)
    c = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 60 <= w <= 220 and 60 <= h <= 220 and a / (w * h) < 0.3 and 0.5 < w / h < 2.0:
            c.append((ce[i], (w + h) / 2))
    best = None
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = np.hypot(*(c[i][0] - c[j][0]))
            dx = abs(c[i][0][0] - c[j][0][0])
            dy = abs(c[i][0][1] - c[j][0][1])
            # the ruler may be tilted: accept up to 15 deg instead of demanding a horizontal pair
            if 1500 < d < 3600 and dx > 0 and dy <= dx * math.tan(math.radians(15.0)) + 10:
                sc_ = abs(d - 2362)
                if best is None or sc_ < best[0]:
                    best = (sc_, c[i][0], c[j][0])
    if best is None:
        raise SystemExit('cross marks not found (%d candidates)' % len(c))
    p, q = sorted([best[1], best[2]], key=lambda v: (v[0], v[1]))
    return [refine_cross(g, *p), refine_cross(g, *q)]
