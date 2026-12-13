"""Stage A of the scan2dxf pipeline: calibration, line mask, skeleton, gap bridging and faces.

The stage turns a scan into ``A.pkl`` (scale, reference crosses, bridged skeleton, face labels).
Everything here is independent of the GUI and of the stage B geometry code, so it can be
imported and unit-tested without tkinter or a display.
"""

import math
import os
import pickle
from collections import deque

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import medfilt
from scipy.spatial import cKDTree
from skimage.filters import apply_hysteresis_threshold
from skimage.graph import route_through_array
from skimage.morphology import skeletonize

from s2d.crosses_and_edge import find_crosses, find_crosses_any, load, sheet_box
from s2d.dxf_io import imread_u, imwrite_u

K8 = np.ones((3, 3), np.uint8)


def endpoints(s):
    """line ends, tolerant to tiny 3-pixel triangles at the tip (win = pixels in 9x9 window)"""
    s8 = s.astype(np.uint8)
    win = cv2.boxFilter(s8, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
    cand = s & (win <= 6.5)
    n, lab, st, ce = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    out = np.zeros_like(s, bool)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        k = np.argmin(win[ys, xs])
        out[ys[k], xs[k]] = True
    return out


def tips(s):
    k = cv2.filter2D(s.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    return np.argwhere(s & (k == 2))


FILL = []


def auto_thresholds(d, box, say=None):
    """Hysteresis thresholds from the scan itself: the burnt line is the darkest ~0.1% of the sheet (relative to the local
    background), wood texture sets the noise floor. Standard-contrast scans keep the long-validated defaults 45/85."""
    log = print if say is None else say
    x0, y0, x1, y1 = box
    dd = d[y0 + 40 : y1 - 40, x0 + 40 : x1 - 40]
    line = float(np.percentile(dd, 99.9))
    noise = float(np.percentile(dd, 90))
    hi = float(np.clip(0.465 * line, 35, 140))
    lo = max(0.50 * hi, 1.25 * noise)
    lo = min(lo, 0.75 * hi)
    if abs(hi - 85) <= 0.12 * 85 and abs(lo - 45) <= 0.15 * 45:
        hi, lo = 85, 45  # ordinary scan: use the validated defaults
    log("line thresholds (auto): lo %d hi %d  [line contrast %.0f, texture %.0f]" % (round(lo), round(hi), line, noise))
    return int(round(lo)), int(round(hi))


def line_mask(g, box, SC, T_LO=None, T_HI=None, fills=None, say=None):
    log = print if say is None else say
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    d = bg.astype(np.int16) - g.astype(np.int16)
    if os.environ.get("T_LO") or os.environ.get("T_HI") or T_LO is not None or T_HI is not None:
        T_LO = int(os.environ.get("T_LO", 45)) if T_LO is None else T_LO
        T_HI = int(os.environ.get("T_HI", 85)) if T_HI is None else T_HI
        log("line thresholds (manual): lo %d hi %d" % (T_LO, T_HI))
    else:
        T_LO, T_HI = auto_thresholds(d, box, say=log)
    m = apply_hysteresis_threshold(d, T_LO, T_HI)
    x0, y0, x1, y1 = box
    mg = 25
    z = np.zeros_like(m)
    z[y0 + mg : y1 - mg, x0 + mg : x1 - mg] = True
    m &= z
    # close tab-sized gaps (<= ~1.8 mm) along the two sheet axes only: a gap in an axis-parallel line is a laser tab, not a break
    L_ = int(1.8 * SC) | 1
    mu = m.astype(np.uint8)
    mh = cv2.morphologyEx(mu, cv2.MORPH_CLOSE, np.ones((1, L_), np.uint8))
    mv = cv2.morphologyEx(mu, cv2.MORPH_CLOSE, np.ones((L_, 1), np.uint8))
    # keep only thin fills (a gap in a line ~ line thickness); a fat fill is the space between two close parallel lines (narrow slot), which must stay open
    TH = int(1.1 * SC)
    HH, WW = mu.shape

    def run_len(r, c, dr, dc):
        n_ = 0
        while 0 <= r < HH and 0 <= c < WW and mu[r, c] and n_ < 400:
            n_ += 1
            r += dr
            c += dc
        return n_

    def thin_fill(mc, horiz):
        fl = (mc > 0) & (mu == 0)
        nn_, ll_, ss_, _ = cv2.connectedComponentsWithStats(fl.astype(np.uint8), connectivity=8)
        ok = np.zeros(nn_, bool)
        for i in range(1, nn_):
            x_, y_, w_, h_, a_ = ss_[i]
            if horiz:
                if h_ > TH:
                    continue
                r = y_ + h_ // 2
                rl = run_len(r, x_ - 2, -1, 0) + run_len(r, x_ - 2, 1, 0)
                rr = run_len(r, x_ + w_ + 1, -1, 0) + run_len(r, x_ + w_ + 1, 1, 0)
                ok[i] = max(rl, rr) <= h_ + 10 + 0.4 * SC
                # a laser tab is a gap IN a line: the rows just above/below the strip are empty. Dark pixels beside the strip = a pocket of a tooth/notch -> do not fill it
                if ok[i]:
                    xa, xb = x_ + int(0.2 * w_), x_ + max(int(0.8 * w_), int(0.2 * w_) + 1)
                    fa = (mu[max(y_ - 4, 0) : max(y_ - 1, 1), xa:xb] > 0).mean() if y_ > 1 else 0
                    fb = (mu[min(y_ + h_ + 1, HH - 1) : min(y_ + h_ + 4, HH), xa:xb] > 0).mean()
                    if max(fa, fb) > 0.30:
                        ok[i] = False
            else:
                if w_ > TH:
                    continue
                c = x_ + w_ // 2
                rl = run_len(y_ - 2, c, 0, -1) + run_len(y_ - 2, c, 0, 1)
                rr = run_len(y_ + h_ + 1, c, 0, -1) + run_len(y_ + h_ + 1, c, 0, 1)
                ok[i] = max(rl, rr) <= w_ + 10 + 0.4 * SC
                if ok[i]:
                    ya, yb = y_ + int(0.2 * h_), y_ + max(int(0.8 * h_), int(0.2 * h_) + 1)
                    fa = (mu[ya:yb, max(x_ - 4, 0) : max(x_ - 1, 1)] > 0).mean() if x_ > 1 else 0
                    fb = (mu[ya:yb, min(x_ + w_ + 1, WW - 1) : min(x_ + w_ + 4, WW)] > 0).mean()
                    if max(fa, fb) > 0.30:
                        ok[i] = False
        return ok[ll_]

    m = (mu > 0) if os.environ.get("NOCLOSE") else ((mu > 0) | thin_fill(mh, True) | thin_fill(mv, False))
    m &= z
    # remember what the closing filled: those are the laser tabs (uncut bridges), they go to the TABS layer
    nF, labF, stF, _ = cv2.connectedComponentsWithStats((m & ~(mu > 0)).astype(np.uint8), connectivity=8)
    target = FILL if fills is None else fills
    target.clear()
    for i in range(1, nF):
        x_, y_, w_, h_, a_ = stF[i]
        if max(w_, h_) / SC < 0.3:
            continue
        if w_ >= h_:
            target.append(((int(x_), int(y_ + h_ // 2)), (int(x_ + w_), int(y_ + h_ // 2)), w_ / SC))
        else:
            target.append(((int(x_ + w_ // 2), int(y_)), (int(x_ + w_ // 2), int(y_ + h_)), h_ / SC))
    if fills is not None:
        FILL[:] = fills
    m8 = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    inv = (m8 == 0).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(inv, connectivity=4)
    small = st[:, 4] < 3000
    small[0] = False
    m8[small[lab]] = 1  # fill tiny holes (skeleton loops at line ends)
    return m8 > 0


def clean_components(sk, SC, minlen_mm=120, minbox_mm=20):
    n, lab, st, ce = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    info = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        L = a / SC
        box = max(w, h) / SC
        if L >= minlen_mm or box >= minbox_mm * 2:
            keep[i] = True
        info.append((i, L, box, keep[i]))
    return keep[lab], info


def run(path, out, ruler_mm=100.0, dpi=None, fallback_dpi=None, say=None):
    log = print if say is None else say
    g = load(path)
    H, W = g.shape
    scale_source = "crosses"
    try:
        a, b = find_crosses(g)
        d = float(np.hypot(*(b - a)))
        SC = d / ruler_mm
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        log(
            "crosses",
            a.round(2),
            b.round(2),
            "dist %.2f px -> %.4f px/mm (%.1f dpi) ruler angle %.3f" % (d, SC, SC * 25.4, ang),
        )
    except SystemExit:
        if fallback_dpi is None:
            raise
        a = b = None
        ang = 0.0
        SC = float(fallback_dpi) / 25.4
        scale_source = "dpi"
        log("cross marks not found -> DPI fallback: %.1f dpi -> %.4f px/mm" % (fallback_dpi, SC))
    box = sheet_box(g)
    log("sheet box px", box)
    fills = []
    m = line_mask(g, box, SC, fills=fills, say=log)
    sk = skeletonize(m)
    sk_all = sk.copy()
    sk, info = clean_components(sk, SC)
    # recover short but strong line pieces lying next to the kept skeleton (e.g. a slot edge isolated by gaps)
    kk0 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    d0 = cv2.GaussianBlur(
        (cv2.morphologyEx(g, cv2.MORPH_CLOSE, kk0).astype(np.int16) - g.astype(np.int16)).astype(np.float32),
        (0, 0),
        1.0,
    )
    dist_k = cv2.distanceTransform((~sk).astype(np.uint8), cv2.DIST_L2, 3)
    nC, labC, stC, _ = cv2.connectedComponentsWithStats((sk_all & ~sk).astype(np.uint8), connectivity=8)
    rec = 0
    for i in range(1, nC):
        if stC[i, 4] < 2.5 * SC:
            continue
        ys_, xs_ = np.nonzero(labC == i) if stC[i, 4] < 20000 else (None, None)
        if ys_ is None:
            continue
        md0 = float(d0[ys_, xs_].mean())
        near = dist_k[ys_, xs_].min() <= 3 * SC and max(stC[i, 2], stC[i, 3]) >= 3 * SC
        small_part = (
            stC[i, 4] >= 60 * SC and md0 >= 65 and stC[i, 2] >= 8 * SC and stC[i, 3] >= 8 * SC
        )  # a small standalone part outline
        if md0 >= 65 and (near or small_part):
            sk[ys_, xs_] = True
            rec += 1
    log("recovered strong short pieces:", rec)
    log(
        "skeleton px",
        int(sk.sum()),
        "components kept",
        sum(1 for i in info if i[3]),
        "dropped",
        sum(1 for i in info if not i[3]),
    )
    ys = np.nonzero(sk)[0]
    Y0 = 0 if a is None else max(int(ys.min()) - 20, 0)
    Y1 = min(int(ys.max()) + 20, H)
    sk = sk[Y0:Y1].copy()
    Hh, Ww = sk.shape

    # --- spurs
    def nbrs(s, x, y):
        return [
            (x + dx, y + dy)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dx or dy) and 0 <= x + dx < Ww and 0 <= y + dy < Hh and s[y + dy, x + dx]
        ]

    sk2 = sk.copy()
    removed = 0
    for y, x in np.argwhere(endpoints(sk2)):
        path = [(x, y)]
        seen = {(x, y)}
        cur = (x, y)
        hit = False
        while len(path) < 30:
            nb = [q for q in nbrs(sk2, *cur) if q not in seen]
            if len(nbrs(sk2, *cur)) >= 3 and len(path) > 1:
                hit = True
                break
            if not nb:
                break
            cur = nb[0]
            seen.add(cur)
            path.append(cur)
        if hit:
            for px, py in path[:-1]:
                sk2[py, px] = False
            removed += 1
    log("spurs removed", removed)
    sk_orig = sk2.copy()
    # --- bridge gaps
    bridged = sk2
    gaps = []
    unresolved = []
    MAXG = int(7 * SC)  # up to 7 mm

    def bfs_own(e, limit=90):
        seen = {e: 0}
        dq = deque([e])
        while dq:
            cur = dq.popleft()
            dd = seen[cur]
            if dd >= limit:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (cur[0] + dx, cur[1] + dy)
                    if (dx or dy) and q not in seen and 0 <= q[0] < Ww and 0 <= q[1] < Hh and sk2[q[1], q[0]]:
                        seen[q] = dd + 1
                        dq.append(q)
        return seen

    for rnd in range(4):
        deleted = False
        unresolved = []
        ep = endpoints(sk2)
        # laser tab ends often curl slightly, which fools the window test: add free tips of the thinned skeleton
        thin = skeletonize(sk2)
        for ty, tx in tips(thin):
            if ep[max(ty - 6, 0) : ty + 7, max(tx - 6, 0) : tx + 7].any():
                continue
            ow = bfs_own((int(tx), int(ty)), limit=40)
            if len(ow) >= 30 and not any(dd <= 25 and len(nbrs(thin, *q)) >= 3 for q, dd in ow.items()):
                ep[ty, tx] = True
        ep = np.argwhere(ep)
        log("open ends", len(ep))
        ys2, xs2 = np.nonzero(sk2)
        P = np.c_[xs2, ys2]
        tree = cKDTree(P)

        for y, x in ep:
            own = bfs_own((x, y))
            if len(own) < 20:
                unresolved.append((x, y, "stub"))
                continue
            jd0 = [dd for q, dd in own.items() if dd <= 14 and len(nbrs(sk2, *q)) >= 3]
            if jd0:  # tiny side spur sitting on a line: delete it, it is not a real line end
                dj0 = min(jd0)
                for q, dd in own.items():
                    if dd < dj0:
                        bridged[q[1], q[0]] = False
                deleted = True
                continue
            back = np.array([q for q, dd in own.items() if 10 <= dd <= 60], float)
            if len(back) < 5:
                unresolved.append((x, y, "short"))
                continue
            dv = np.array([x, y], float) - back.mean(0)
            dv /= np.hypot(*dv)
            idx = tree.query_ball_point([x, y], MAXG)
            best = None
            for i in idx:
                q = (int(P[i][0]), int(P[i][1]))
                if q in own and own[q] < 90:
                    continue
                w = np.array(q, float) - [x, y]
                t = w @ dv
                lat = abs(w[0] * dv[1] - w[1] * dv[0])
                if t <= 0 or t > MAXG or lat > 4 + 0.23 * t:
                    continue
                if t > 2.5 * SC:  # long gap: the far side must continue the same line
                    nb_ = P[tree.query_ball_point([q[0], q[1]], 14)].astype(float)
                    if len(nb_) < 6:
                        continue
                    uu, ss, vv = np.linalg.svd(nb_ - nb_.mean(0), full_matrices=False)
                    if abs(vv[0] @ dv) < 0.9 or lat > 3 + 0.06 * t:
                        continue
                sc = t + 2.5 * lat
                if best is None or sc < best[0]:
                    best = (sc, q, t, lat)
            if best is None:
                jd = [dd for q, dd in own.items() if dd <= 70 and len(nbrs(sk2, *q)) >= 3]
                if jd:
                    dj = min(jd)
                    br = [q for q, dd in own.items() if dd < dj]
                    axok = False
                    if len(br) >= 35:
                        pb = np.array(br, float)
                        vb = np.linalg.svd(pb - pb.mean(0), full_matrices=False)[2][0]
                        angb = abs(math.degrees(math.atan2(vb[1], vb[0]))) % 90
                        axok = min(angb, 90 - angb) < 8  # cracks are oblique, cut edges are axis-parallel
                    if axok and float(np.mean([d0[q[1] + Y0, q[0]] for q in br])) >= 60:
                        unresolved.append((x, y, "strong"))
                        continue  # a real strong line end, not a spur
                    for q, dd in own.items():
                        if dd < dj:
                            bridged[q[1], q[0]] = False
                            sk2[q[1], q[0]] = False
                    deleted = True
                    continue
                for y2, x2 in ep:
                    if (x2, y2) == (x, y) or (x2, y2) in own:
                        continue
                    dd = math.hypot(x2 - x, y2 - y)
                    if dd <= 2.5 * SC and (best is None or dd < best[0]):
                        best = (dd, (x2, y2), dd, 0)
            if best is None:
                for i in idx:
                    q = (int(P[i][0]), int(P[i][1]))
                    if q in own:
                        continue
                    dd = math.hypot(q[0] - x, q[1] - y)
                    if dd <= 2.5 * SC and (best is None or dd < best[0]):
                        best = (dd, q, dd, 0)
            if best is None:
                unresolved.append((x, y, "none"))
                continue
            cv2.line(bridged.view(np.uint8), (x, y), best[1], 1, 1)
            gaps.append(dict(p0=(x, y + Y0), p1=(best[1][0], best[1][1] + Y0), mm=best[2] / SC))

        if not deleted:
            break
    # long faint gaps: route a min-cost path along the darkness map between two aligned open ends
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    dmap = cv2.morphologyEx(g[Y0:Y1], cv2.MORPH_CLOSE, kk).astype(np.int16) - g[Y0:Y1].astype(np.int16)
    dmap = cv2.GaussianBlur(dmap.astype(np.float32), (0, 0), 2.0)
    # weak long bridges (>3 mm over almost no dark line) are separators, not edges: erase them, trim hooks
    keep_g = []
    for gp in gaps:
        (ax_, ay_), (bx_, by_) = gp["p0"], gp["p1"]
        ay_ -= Y0
        by_ -= Y0
        if gp["mm"] <= 3.0:
            keep_g.append(gp)
            continue
        nn = max(int(math.hypot(bx_ - ax_, by_ - ay_)), 2)
        xs_ = np.linspace(ax_, bx_, nn).astype(int)
        ys_ = np.linspace(ay_, by_, nn).astype(int)
        md_ = np.mean([dmap[max(yy - 4, 0) : yy + 5, max(xx - 4, 0) : xx + 5].max() for xx, yy in zip(xs_, ys_)])
        if md_ < 31:  # dmap is blurred, so thresholds are lower than raw darkness
            mk = np.zeros(bridged.shape, np.uint8)
            cv2.line(mk, (int(ax_), int(ay_)), (int(bx_), int(by_)), 1, 3)
            bridged &= ~((mk > 0) & ~sk_orig)
            log("weak bridge erased", gp["p0"], gp["p1"], "mm %.1f mean d %.1f" % (gp["mm"], md_))
        else:
            keep_g.append(gp)
    gaps[:] = keep_g

    # trim short hooks: a tail that turns >60 deg within 3 mm of its end is cut back to the turn
    def trim_hooks():
        for y, x in np.argwhere(tips(bridged)):
            own = bfs_own((x, y), limit=100)
            pts = sorted(own.items(), key=lambda kv: kv[1])
            if len(pts) < 40:
                continue
            # walk back along the single path
            seq = [(x, y)]
            seen = {(x, y)}
            cur = (x, y)
            while len(seq) < 90:
                nbq = [q for q in nbrs(bridged, *cur) if q not in seen]
                if len(nbq) != 1:
                    break
                cur = nbq[0]
                seen.add(cur)
                seq.append(cur)
            if len(seq) < 60:
                continue
            tail = np.array(seq[:8], float)
            far = np.array(seq[30:60], float)
            v1 = tail[0] - tail[-1]
            v2 = far[0] - far[-1]
            if np.hypot(*v1) < 3 or np.hypot(*v2) < 3:
                continue
            cosang = (v1 @ v2) / (np.hypot(*v1) * np.hypot(*v2))
            if cosang > 0.5:
                continue  # not a hook
            # cut at the sharpest turn within first 70 px
            best_i, best_c = None, 1.0
            for i in range(8, 70):
                a1 = np.array(seq[i]) - np.array(seq[i - 8])
                a2 = np.array(seq[min(i + 8, len(seq) - 1)]) - np.array(seq[i])
                if np.hypot(*a1) < 3 or np.hypot(*a2) < 3:
                    continue
                c = (a1 @ a2) / (np.hypot(*a1) * np.hypot(*a2))
                if c < best_c:
                    best_c, best_i = c, i
            if best_i is not None and best_c < 0.5:
                for px_, py_ in seq[:best_i]:
                    bridged[py_, px_] = False
                log("hook trimmed at", (x, y + Y0), "px", best_i)

    trim_hooks()

    # Manhattan L-closure: two nearby open ends are joined by an axis-parallel L that follows more dark line
    def l_close():
        bsk = skeletonize(bridged)

        def bfs_t(e, limit):
            seen = {e: 0}
            dq = deque([e])
            while dq:
                cur = dq.popleft()
                dd = seen[cur]
                if dd >= limit:
                    continue
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        q = (cur[0] + dx, cur[1] + dy)
                        if (dx or dy) and q not in seen and 0 <= q[0] < Ww and 0 <= q[1] < Hh and bsk[q[1], q[0]]:
                            seen[q] = dd + 1
                            dq.append(q)
            return seen

        def free_tip(e):
            ow = bfs_t(e, 70)
            if len(ow) < 60:
                return False
            return not any(dd <= 60 and len(nbrs(bsk, *q)) >= 3 for q, dd in ow.items())

        eps2 = [(int(x), int(y)) for (y, x) in tips(bsk)]
        eps2 = [e for e in eps2 if free_tip(e)]
        done = set()
        for e1 in eps2:
            if e1 in done:
                continue
            own1 = bfs_t(e1, 150)
            best = None
            if len(own1) < 60:
                continue
            for e2 in eps2:
                if e2 == e1 or e2 in done or e2 in own1:
                    continue
                dx, dy = e2[0] - e1[0], e2[1] - e1[1]
                if max(abs(dx), abs(dy)) > 8 * SC or min(abs(dx), abs(dy)) < 3:
                    continue
                dd = math.hypot(dx, dy)
                if best is None or dd < best[0]:
                    best = (dd, e2)
            if best is None:
                continue
            e2 = best[1]
            optA = [e1, (e1[0], e2[1]), e2]
            optB = [e1, (e2[0], e1[1]), e2]

            def score(o):
                m_ = np.zeros(bridged.shape, np.uint8)
                cv2.polylines(m_, [np.array(o, np.int32)], False, 1, 1)
                ys3, xs3 = np.nonzero(m_)
                return float(np.mean([dmap[y3, x3] for y3, x3 in zip(ys3, xs3)]))

            o = optA if score(optA) > score(optB) else optB
            cv2.polylines(bridged.view(np.uint8), [np.array(o, np.int32)], False, 1, 1)
            gaps.append(dict(p0=(e1[0], e1[1] + Y0), p1=(e2[0], e2[1] + Y0), mm=best[0] / SC))
            done.add(e1)
            done.add(e2)
            log("L-closure", (e1[0], e1[1] + Y0), "->", (e2[0], e2[1] + Y0))

    l_close()
    # last resort for ends nobody could resolve: join to the nearest foreign skeleton pixel within 7 mm
    ys2, xs2 = np.nonzero(bridged)
    P = np.c_[xs2, ys2]
    tree = cKDTree(P)
    still = []
    open_now = set((int(xx), int(yy)) for yy, xx in np.argwhere(endpoints(bridged)))
    for x, y, why in unresolved:
        if (x, y) not in open_now:
            continue
        own = bfs_own((x, y), limit=120)
        best = None
        for i in tree.query_ball_point([x, y], MAXG):
            q = (int(P[i][0]), int(P[i][1]))
            if q in own:
                continue
            dd = math.hypot(q[0] - x, q[1] - y)
            if best is None or dd < best[0]:
                best = (dd, q)
        if best is None:
            still.append((x, y, why))
            continue
        cv2.line(bridged.view(np.uint8), (x, y), best[1], 1, 1)
        gaps.append(dict(p0=(x, y + Y0), p1=(best[1][0], best[1][1] + Y0), mm=best[0] / SC))
    unresolved = still
    eps_ = [(int(x), int(y)) for (y, x) in np.argwhere(endpoints(bridged))]
    info_ = {}
    for x, y in eps_:
        own = bfs_own((x, y), limit=150)
        back = np.array([q for q, dd in own.items() if 10 <= dd <= 70], float)
        if len(back) < 5:
            continue
        dv = np.array([x, y], float) - back.mean(0)
        dv /= np.hypot(*dv)
        info_[(x, y)] = (own, dv)
    used = set()
    for (x, y), (own, dv) in info_.items():
        if (x, y) in used:
            continue
        best = None
        for (x2, y2), (own2, dv2) in info_.items():
            if (x2, y2) == (x, y) or (x2, y2) in used or (x2, y2) in own:
                continue
            w = np.array([x2 - x, y2 - y], float)
            t = w @ dv
            lat = abs(w[0] * dv[1] - w[1] * dv[0])
            if t < 2.5 * SC or t > 45 * SC or lat > 3 * SC + 0.15 * t:
                continue
            if (-dv2) @ dv < 0.85:
                continue  # the two ends must point at each other
            sc = t + 3 * lat
            if best is None or sc < best[0]:
                best = (sc, (x2, y2), t)
        if best is None:
            continue
        x2, y2 = best[1]
        pad = 60
        xa, xb = max(min(x, x2) - pad, 0), min(max(x, x2) + pad, Ww)
        ya, yb = max(min(y, y2) - pad, 0), min(max(y, y2) + pad, Hh)
        sub = dmap[ya:yb, xa:xb]
        cost = 1.0 / (1.0 + np.clip(sub, 0, 80) / 8.0) ** 2
        path, _ = route_through_array(cost, (y - ya, x - xa), (y2 - ya, x2 - xa), fully_connected=True, geometric=True)
        pl = np.array(path)
        L = len(pl)
        md = float(sub[pl[:, 0], pl[:, 1]].mean())
        log(
            "route gap",
            (x, y + Y0),
            "->",
            (x2, y2 + Y0),
            "len %.1f mm straight %.1f mm mean d %.1f" % (L / SC, best[2] / SC, md),
        )
        if L <= 1.3 * best[2] and md >= 14:
            for py, px in path:
                bridged[py + ya, px + xa] = True
            gaps.append(dict(p0=(x, y + Y0), p1=(x2, y2 + Y0), mm=best[2] / SC))
            used.add((x, y))
            used.add((x2, y2))
    # final sweep: ends that are still open after bridging (e.g. created by earlier bridges)
    for y, x in np.argwhere(endpoints(bridged)):
        own = bfs_own((x, y), limit=120)
        if len(own) < 20:
            continue
        back = np.array([q for q, dd in own.items() if 10 <= dd <= 60], float)
        if len(back) < 5:
            continue
        dv = np.array([x, y], float) - back.mean(0)
        dv /= np.hypot(*dv)
        ys2, xs2 = np.nonzero(bridged)
        P = np.c_[xs2, ys2]
        tree = cKDTree(P)
        best = None
        for i in tree.query_ball_point([x, y], MAXG):
            q = (int(P[i][0]), int(P[i][1]))
            if q in own:
                continue
            w = np.array(q, float) - [x, y]
            t = w @ dv
            lat = abs(w[0] * dv[1] - w[1] * dv[0])
            if t <= 0 or lat > 5 + 0.35 * t:
                continue  # the bridge must continue the line, not turn sideways
            dd = math.hypot(q[0] - x, q[1] - y)
            if best is None or dd < best[0]:
                best = (dd, q)
        if best is None:
            continue
        cv2.line(bridged.view(np.uint8), (x, y), best[1], 1, 1)
        gaps.append(dict(p0=(x, y + Y0), p1=(best[1][0], best[1][1] + Y0), mm=best[0] / SC))
    log("bridged", len(gaps), "gaps; mm:", np.round(sorted(g_["mm"] for g_ in gaps), 2).tolist())
    log("unresolved ends", len(unresolved), [(u[0], u[1] + Y0, u[2]) for u in unresolved[:20]])
    # --- separators: a weak (faint) bridge between two closed regions is not a cut line -> merge them
    inv0 = (~bridged).astype(np.uint8)
    n0, lab0 = cv2.connectedComponents(inv0, connectivity=4)
    out0 = lab0[3, 3]
    for gp in list(gaps):
        if gp["mm"] < 2.5:
            continue
        (ax_, ay_), (bx_, by_) = gp["p0"], gp["p1"]
        ay_ -= Y0
        by_ -= Y0
        nn = max(int(math.hypot(bx_ - ax_, by_ - ay_)), 2)
        xs_ = np.linspace(ax_, bx_, nn).astype(int)
        ys_ = np.linspace(ay_, by_, nn).astype(int)
        md_ = np.mean([dmap[max(yy - 4, 0) : yy + 5, max(xx - 4, 0) : xx + 5].max() for xx, yy in zip(xs_, ys_)])
        if md_ >= 35:
            continue
        ux, uy = (bx_ - ax_), (by_ - ay_)
        L_ = math.hypot(ux, uy) or 1.0
        nx, ny = -uy / L_, ux / L_
        mx, my = (ax_ + bx_) // 2, (ay_ + by_) // 2
        la = lab0[int(np.clip(my + 12 * ny, 0, Hh - 1)), int(np.clip(mx + 12 * nx, 0, Ww - 1))]
        lb = lab0[int(np.clip(my - 12 * ny, 0, Hh - 1)), int(np.clip(mx - 12 * nx, 0, Ww - 1))]
        if la != lb and la != out0 and lb != out0 and la > 0 and lb > 0:
            mk = np.zeros(bridged.shape, np.uint8)
            cv2.line(mk, (int(ax_), int(ay_)), (int(bx_), int(by_)), 1, 3)
            bridged &= ~((mk > 0) & ~sk_orig)
            log("separator between two regions removed", gp["p0"], gp["p1"], "mean d %.1f" % md_)
    # --- faces
    inv = (~bridged).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    areas = np.bincount(lab.ravel(), minlength=n)
    outside = lab[3, 3]
    faces = []
    for i in range(1, n):
        if i == outside or areas[i] / SC**2 < 20:
            continue
        yy, xx = np.nonzero(lab == i)
        if xx.min() <= 2 or yy.min() <= 2 or xx.max() >= Ww - 3 or yy.max() >= Hh - 3:
            continue
        faces.append(
            dict(
                id=i,
                area=float(areas[i] / SC**2),
                bbox=(int(xx.min()), int(yy.min() + Y0), int(xx.max()), int(yy.max() + Y0)),
            )
        )
    log("faces", len(faces))
    for f in faces:
        log("  face %d area %.0f mm2 bbox %s" % (f["id"], f["area"], f["bbox"]))
    gaps = list(gaps) + [dict(p0=p0_, p1=p1_, mm=mm_) for (p0_, p1_, mm_) in fills]
    pickle.dump(
        dict(
            SC=SC,
            a=a,
            b=b,
            ang=ang,
            Y0=Y0,
            bridged=bridged,
            sk_orig=sk_orig,
            lab=lab,
            faces=faces,
            gaps=gaps,
            shape=g.shape,
            scale_source=scale_source,
        ),
        open(out + "/A.pkl", "wb"),
    )
    # overlay
    f3 = 5
    sm = cv2.cvtColor(cv2.resize(g[Y0:Y1], (Ww // f3, Hh // f3), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    rng = np.random.RandomState(1)
    for f in faces:
        mm = cv2.resize((lab == f["id"]).astype(np.uint8), (Ww // f3, Hh // f3), interpolation=cv2.INTER_NEAREST) > 0
        sm[mm] = (0.6 * sm[mm] + 0.4 * rng.randint(60, 255, 3)).astype(np.uint8)
    bs = cv2.resize((bridged & ~sk_orig).astype(np.uint8) * 255, (Ww // f3, Hh // f3), interpolation=cv2.INTER_AREA) > 0
    sm[cv2.dilate(bs.astype(np.uint8), np.ones((3, 3))) > 0] = (0, 0, 255)
    for x, y, why in unresolved:
        cv2.circle(sm, (x // f3, y // f3), 8, (255, 0, 255), 2)
    imwrite_u(out + "/A_overlay.png", sm)


def silhouette_A(path, out, ruler_mm=100.0, fallback_dpi=None, say=None):
    log = print if say is None else say
    im = imread_u(path, cv2.IMREAD_COLOR)
    g = load(path)
    scale_source = "crosses"
    try:
        a, b = find_crosses_any(g)
        d = float(np.hypot(*(b - a)))
        SC = d / ruler_mm
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        log(
            "crosses",
            a.round(2),
            b.round(2),
            "dist %.2f px -> %.4f px/mm (%.1f dpi) ruler angle %.3f" % (d, SC, SC * 25.4, ang),
        )
    except SystemExit:
        if fallback_dpi is None:
            raise
        a = b = None
        ang = 0.0
        SC = float(fallback_dpi) / 25.4
        scale_source = "dpi"
        log("cross marks not found -> DPI fallback: %.1f dpi -> %.4f px/mm" % (fallback_dpi, SC))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (0, 0), 1.5).astype(np.float32)
    coloured = np.percentile(sat[::4, ::4], 99) > 60
    gf = g.astype(np.float32)
    if coloured:
        F = sat
        m0 = cv2.GaussianBlur(sat, (0, 0), 2) > 45
        log("silhouette mode: coloured scan, part = saturated wood")
    else:
        mu = cv2.blur(gf, (9, 9))
        sd = np.sqrt(np.maximum(cv2.blur(gf * gf, (9, 9)) - mu * mu, 0))
        F = cv2.GaussianBlur(gf, (0, 0), 2.0)
        m0 = cv2.GaussianBlur(sd, (0, 0), 4) > 2.5
        log("silhouette mode: grey scan, part = textured wood")
    m0 = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(m0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = g.shape
    lab = np.zeros((H, W), np.int32)
    faces = []
    minA = 400 * SC**2
    for c in cs:
        if cv2.contourArea(c) < minA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3:
            continue
        P = c[:, 0, :].astype(np.float64)
        # outward normals from a smoothed contour
        k = 15
        Ps = np.array(
            [
                np.convolve(np.r_[P[-k:, i], P[:, i], P[:k, i]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
                for i in (0, 1)
            ]
        ).T
        T = np.roll(Ps, -3, 0) - np.roll(Ps, 3, 0)
        T /= np.maximum(np.hypot(*T.T), 1e-9)[:, None]
        N = np.c_[T[:, 1], -T[:, 0]]
        area_s = 0.5 * np.sum(Ps[:, 0] * np.roll(Ps[:, 1], -1) - np.roll(Ps[:, 0], -1) * Ps[:, 1])
        if area_s < 0:
            N = -N  # make N point outward whichever way findContours ran
        probe = Ps + N * 6
        # make sure N is outward: probe must be outside the mask
        ins = m0[
            np.clip(np.round(probe[:, 1]).astype(int), 0, H - 1), np.clip(np.round(probe[:, 0]).astype(int), 0, W - 1)
        ].mean()
        if ins > 0.5:
            N = -N
        ts = np.arange(-14, 14.01, 0.5) if coloured else np.arange(-50, 50.01, 0.5)
        prof = np.array(
            [map_coordinates(F, [P[:, 1] + N[:, 1] * t, P[:, 0] + N[:, 0] * t], order=1, mode="nearest") for t in ts]
        ).T
        dv = np.gradient(prof, axis=1)
        off = ts[np.argmin(dv, axis=1)]
        # robust smoothing of the offsets along the contour
        offm = medfilt(np.r_[off[-25:], off, off[:25]], 25)[25:-25]
        Q = P + N * offm[:, None]
        mk = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mk, [np.round(Q * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
        fid = len(faces) + 1
        lab[mk > 0] = fid
        yy, xx = np.nonzero(mk)
        faces.append(
            dict(
                id=fid, area=float(mk.sum() / SC**2), bbox=(int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max()))
            )
        )
        log(
            "  part %d area %.0f mm2 bbox %s, edge shift median %.2f px (%.2f mm)"
            % (fid, faces[-1]["area"], faces[-1]["bbox"], np.median(offm), np.median(offm) / SC)
        )
    log("faces", len(faces))
    lab_ = lab.copy()
    lab_[lab == 0] = 0
    edge = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    pickle.dump(
        dict(
            SC=SC,
            a=a,
            b=b,
            ang=ang,
            Y0=0,
            bridged=edge,
            sk_orig=edge,
            lab=lab,
            faces=faces,
            gaps=[],
            shape=g.shape,
            mode="silhouette",
            scale_source=scale_source,
        ),
        open(out + "/A.pkl", "wb"),
    )
