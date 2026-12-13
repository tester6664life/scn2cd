#!/usr/bin/env python3
"""scan2dxf - scan of laser-cut plywood templates -> clean DXF.

Pipeline: two reference crosses (100 mm apart, top of the sheet) give the scale and the sheet skew;
the burnt lines are extracted, gaps bridged, every closed part is traced; edges are fitted as straight
lines (XLINE-style, corners = intersections), curves as arcs/splines, near-axis edges are made exactly
orthogonal, symmetric parts are averaged, short jogs get their own fitted line; the result is written
as an R12 DXF (layers CUT, HOLES, TABS, REF; units mm) plus an overlay PNG (scan + red contour).

usage:  python3 scan2dxf.py scan.png [-o OUTDIR] [--name NAME] [--ruler-mm 100] [--kerf 0.0]
                            [--t-lo 45 --t-hi 85] [--no-overlay] [--debug]
needs:  numpy scipy opencv-python scikit-image
"""
import sys, os, math, pickle, json, argparse, shutil, tempfile, inspect
import numpy as np, cv2
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from s2d.geom import (
    BAND_F,
    MAX_LEDGE_LEN,
    MAX_LEDGE_MM,
    MIN_LEDGE_MM,
    SLIVER_ASPECT,
    SLIVER_DEPTH_MM,
    SLIVER_FLANK_DEG,
    SLIVER_NECK_MM,
    SLIVER_PATH_MM,
    SLOT_W_MAX,
    SLOT_W_MIN,
    _axis,
    band_edge,
    blend_half_pts,
    jog_refine,
    line_circle,
    path_dir,
    pct,
    sliver_clean,
    smooth_join,
    step_clean,
    tls,
    trim_arc,
    turn,
    wmed,
)
from s2d.dxf_io import (
    dedup_points,
    dxf,
    imread_u,
    imwrite_u,
    render_overlay,
    save_s2d,
    snap_points,
)
from s2d.crosses_and_edge import (
    find_crosses,
    find_crosses_any,
    inner_edge_offset,
    load,
    refine_cross,
    sheet_box,
)
from s2d.stage_a import (
    FILL,
    auto_thresholds,
    clean_components,
    endpoints,
    line_mask,
    run,
    silhouette_A,
    tips,
)
from s2d.holes_tabs import (
    HOLE_Q,
    extract_holes,
    extract_tabs,
    verify_faces,
)
from s2d.edges import (
    EPS,
    axis_rescue,
    extract_pixel_contours,
    find_ledge,
    fit_edge,
    fit_face_pieces,
    is_stop_ledge,
    kasa_circle,
    make_curve,
    measure_frame,
    tan_ok,
    tooth_split,
    unstair,
)

LAST_MODE = None   # 'lines' or 'silhouette' after convert()
MIN_PART_MM2 = 600.0   # auto mode: line-mode result is trusted only if its largest part is at least this big

# ======================= stage B: edge fitting, corners, symmetry, tabs, holes, DXF =======================
CLTOL = 0.25; STEP = 0.05
rep = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); rep.append(s)

# Geometry acceptance bands and pure helpers live in s2d.geom and are re-exported here.
# Frame measurement and the per-face edge/notch/spline pipeline live in s2d.edges and are re-exported here.

def is_slot_width(w):
    """True when two opposing walls are close enough to be one laser slot."""
    return SLOT_W_MIN <= w <= SLOT_W_MAX


def simplify_contour(P, kc, kp, simp, csimp):
    """Douglas-Peucker with a separate tolerance for smooth-curve vertices.
    kc marks vertices that belong to a fitted curve (C), kp marks raw keypoints (hard splits).
    Straight runs keep `simp` (crisp corners, sparse vertices); curve runs use `csimp` so a
    spline is not flattened into coarse chords."""
    P = np.asarray(P, float); kc = np.asarray(kc, bool); kp = np.asarray(kp, bool)
    if len(P) <= 8: return P
    def dp(Q, eps):
        if eps <= 0 or len(Q) <= 2: return np.asarray(Q, float)
        return cv2.approxPolyDP(np.asarray(Q, np.float32).reshape(-1, 1, 2), eps, False).reshape(-1, 2).astype(float)
    def mixed(seg, kseg):
        cuts = [0] + [i for i in range(1, len(kseg)) if bool(kseg[i]) != bool(kseg[i - 1])] + [len(kseg) - 1]
        out = [seg[0]]
        for a, b in zip(cuts[:-1], cuts[1:]): out.extend(dp(seg[a:b + 1], csimp if kseg[a] else simp)[1:])
        return np.array(out)
    if kp.any():
        idx = list(np.nonzero(kp)[0]); out = []
        for q in range(len(idx)):
            i0, i1 = idx[q], idx[(q + 1) % len(idx)]
            seg = P[i0:i1 + 1] if i1 > i0 else np.r_[P[i0:], P[:i1 + 1]]
            kseg = kc[i0:i1 + 1] if i1 > i0 else np.r_[kc[i0:], kc[:i1 + 1]]
            out += list(mixed(seg, kseg)[:-1])
        return np.array(out)
    if kc.any() and not kc.all():
        s0 = int(np.argmax(kc[1:] != kc[:-1])) + 1
        P2 = np.r_[P[s0:], P[:s0 + 1]]; K2 = np.r_[kc[s0:], kc[:s0 + 1]]
        return mixed(P2, K2)[:-1]
    eps = csimp if kc.all() else simp
    return cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2).astype(float)

def main(img, out, prefix='template', KERF=0.0, SX=1.0, SY=1.0):
    A = pickle.load(open(out + '/A.pkl', 'rb'))
    SC = A['SC']; lab = A['lab']; Y0 = A['Y0']; faces0 = A['faces']
    g = imread_u(img, cv2.IMREAD_GRAYSCALE)
    no_crosses = A.get('a') is None or A.get('b') is None
    if no_crosses:
        # no reference marks: anchor at the bottom-left of the scan so mm coordinates stay positive
        H = g.shape[0] if g is not None else int(A['shape'][0])
        X0 = np.array([0.0, float(H)], dtype=float)
    else:
        X0 = np.array(A['a'])
    if A.get('scale_source') == 'dpi':
        say('scale source: DPI fallback (%.1f dpi, no cross marks)' % (SC * 25.4))
    # ---------- pixel contours ----------
    pxc = extract_pixel_contours(lab, faces0, Y0)
    # ---------- shear-corrected frame ----------
    ah, av = measure_frame(pxc, A['ang'], SC, say=say)
    rh, rv = math.radians(ah), math.radians(av)
    M = np.array([[math.cos(rh), -math.sin(rv)], [math.sin(rh), math.cos(rv)]]); Minv = np.linalg.inv(M)
    def to_mm(P):
        q = (np.atleast_2d(P) - X0) @ Minv.T / SC; return np.c_[q[:, 0] * SX, -q[:, 1] * SY]
    def to_px(Mm):
        Mm = np.atleast_2d(Mm); return (np.c_[Mm[:, 0] / SX, -Mm[:, 1] / SY] * SC) @ M.T + X0
    OFF = 0.5 / SC - KERF   # outward shift of fitted lines (skeleton bias, minus optional inward kerf offset)
    if A.get('mode') != 'silhouette' and not os.environ.get('S2D_CENTRE'):
        # the part outline is the inner (part-side) edge of the burnt line, not its centre: measure it on this scan
        xin = inner_edge_offset(g, pxc, SC, X0, M)
        if xin is not None:
            say('burnt line: inner edge is %.2f mm from the skeleton (centre) -> outline moved there' % xin)
            OFF = xin - KERF
        else:
            # unmeasured inner edge: stay on the part side of the skeleton, never flip outward
            OFF = -0.5 / SC - KERF
    # ---------- per-face edges ----------
    faces = []; KEPT_T = set()
    for f in [q for q in faces0 if q['area'] > 100]:
        C = to_mm(pxc[f['id']])
        piece = fit_face_pieces(f['id'], C, OFF, say=say, kept_t=KEPT_T)
        items = piece['items']
        faces.append(dict(id=f['id'], V=piece['V'], C=C, items=items, sgn=piece['sgn']))
        say('face %d: DP vertices %d, items %d (S %d, C %d, axis-fitted %d)' % (f['id'], piece['n'], len(items), sum(i['t'] == 'S' for i in items), sum(i['t'] == 'C' for i in items), sum(i.get('axis') is not None for i in items)))
    # ---------- coordinate clusters ----------
    allw = []
    for fc in faces:
        for ax in 'HV':
            E = [i for i in fc['items'] if i['t'] == 'S' and i.get('axis') == ax]; E.sort(key=lambda i: i['coord']); cl = []
            for i in E:
                if cl and i['coord'] - cl[-1][-1]['coord'] <= CLTOL: cl[-1].append(i)
                else: cl.append([i])
            fc.setdefault('cl', {})[ax] = []
            for k, gq in enumerate(cl):
                w = np.array([min(i['len'], 60) for i in gq]); mval = float(np.average([i['coord'] for i in gq], weights=w))
                for i in gq: i['cid'] = k
                fc['cl'][ax].append(dict(m=mval, w=float(w.sum()), val=mval, n=len(gq)))
        it = fc['items']; m = len(it); fc['slots'] = []
        for k in range(m):
            A_, B_, C_ = it[k], it[(k + 1) % m], it[(k + 2) % m]
            if all(x['t'] == 'S' and x.get('axis') for x in (A_, B_, C_)) and A_['axis'] == C_['axis'] != B_['axis'] and A_['d'] @ C_['d'] < 0:
                ax = A_['axis']; w = abs(fc['cl'][ax][C_['cid']]['m'] - fc['cl'][ax][A_['cid']]['m'])
                if is_slot_width(w): fc['slots'].append((ax, A_['cid'], C_['cid'], w)); allw.append(w)
    allw = np.array(allw)
    if len(allw):
        best = max(allw, key=lambda c: np.sum(np.abs(allw - c) <= 0.1)); sel = allw[np.abs(allw - best) <= 0.1]; WSLOT = float(np.round(np.median(sel), 2))
    else: WSLOT = None
    say('slot-like widths: %d found; common slot width %s mm; values %s' % (len(allw), WSLOT, np.round(np.sort(allw), 2).tolist()))
    for fc in faces:
        for ax in 'HV':
            cls = fc['cl'][ax]
            if not cls: continue
            rows = []; rhs = []; K = len(cls)
            for k, c in enumerate(cls): r = np.zeros(K); r[k] = math.sqrt(c['w']); rows.append(r); rhs.append(math.sqrt(c['w']) * c['m'])
            if WSLOT:
                for (a_, i, j, w) in fc['slots']:
                    if a_ != ax or abs(w - WSLOT) > 0.12: continue
                    lo, hi = (i, j) if cls[i]['m'] < cls[j]['m'] else (j, i)
                    r = np.zeros(K); r[hi] = 100.; r[lo] = -100.; rows.append(r); rhs.append(100. * WSLOT)
            sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
            for k, c in enumerate(cls): c['val'] = float(sol[k])
        for i in fc['items']:
            if i['t'] == 'S' and i.get('axis'):
                i['coord'] = fc['cl'][i['axis']][i['cid']]['val']; i['c'] = np.array([0., i['coord']]) if i['axis'] == 'H' else np.array([i['coord'], 0.])
    # ---------- merge collinear ----------
    def same_line(a, b):
        if not (a['t'] == 'S' and b['t'] == 'S' and a['fit'] and b['fit']): return False
        if a['axis'] and a['axis'] == b['axis']: return a['cid'] == b['cid']
        if a['axis'] or b['axis']: return False
        ang = abs(turn(a['d'], b['d'])); nb = np.array([-b['d'][1], b['d'][0]])
        if not (ang < 5 and abs((a['c'] - b['c']) @ nb) < 0.35): return False
        P = np.r_[a['pts'], b['pts']]; c, d = tls(P); n_ = np.array([-d[1], d[0]]); return np.percentile(np.abs((P - c) @ n_), 95) < 0.15
    nchamf = 0
    for fc in faces:
        it = fc['items']; ch = True
        while ch and len(it) > 3:
            ch = False
            for k in range(len(it)):
                a, b = it[k], it[(k + 1) % len(it)]
                if same_line(a, b):
                    a['pts'] = np.r_[a['pts'], b['pts'][1:]]; a['v1'] = b['v1']; a['len'] += b['len']
                    if not a['axis']:
                        c, d = tls(a['pts'])
                        if d @ a['d'] < 0: d = -d
                        a['c'], a['d'] = c, d
                    it.pop((k + 1) % len(it)) if (k + 1) % len(it) > k else it.pop(0); ch = True; break
        # corner rule: a short piece between two straight edges that meet at ~90 deg is a burnt corner blob -> sharp corner
        ch = True
        def chord_len(i): return float(np.hypot(*(i['pts'][-1] - i['pts'][0])))
        while ch and len(it) > 4:
            ch = False
            for k in range(len(it)):
                p_, c_, n_ = it[k - 1], it[k], it[(k + 1) % len(it)]
                if not (p_['t'] == 'S' and n_['t'] == 'S' and p_['fit'] and n_['fit'] and p_ is not n_): continue
                if chord_len(c_) > 2.0 or c_['len'] > 3.0 and c_['t'] == 'S': continue
                if p_['len'] < 1.0 or n_['len'] < 1.0: continue
                tt = abs(turn(p_['d'], n_['d']))
                if 65 <= tt <= 115:
                    it.pop(k); nchamf += 1; ch = True; break
        # second pass (after merging): long straight pieces that continue tangentially between curves belong to the curve
        Vf = fc['V']; chg = True; n2 = 0
        def chv(i):
            v = Vf[i['v1']] - Vf[i['v0']]; return v / max(np.hypot(*v), 1e-9)
        while chg:
            chg = False; mc = len(it)
            for k in range(mc):
                c_, p_, n_ = it[k], it[k - 1], it[(k + 1) % mc]
                if c_['t'] == 'S' and c_.get('fit') and 1.0 <= c_['len'] <= 45 and not p_.get('axis') and not n_.get('axis') and p_ is not n_:
                    if abs(turn(chv(p_), chv(c_))) < 25 and abs(turn(chv(c_), chv(n_))) < 25:
                        c_.update(t='C', fit=False, axis=None); n2 += 1; chg = True
        if n2:
            ch = True
            while ch and len(it) > 2:
                ch = False
                for k in range(len(it)):
                    a, b = it[k], it[(k + 1) % len(it)]
                    if a['t'] == 'C' and b['t'] == 'C' and a is not b and smooth_join(a['pts'], b['pts']):
                        a['pts'] = np.r_[a['pts'], b['pts'][1:]]; a['v1'] = b['v1']; it.pop((k + 1) % len(it)) if (k + 1) % len(it) > k else it.pop(0); ch = True; break
            say('face %d: %d long near-straight pieces joined into the neighbouring smooth curve' % (fc['id'], n2))
        say('face %d: items after merge/corner rule: %d' % (fc['id'], len(it)))
    say('chamfers collapsed to sharp 90-degree corners: %d' % nchamf)
    # ---------- nodes / polygons ----------
    def inter(a, b):
        den = a['d'][0] * b['d'][1] - a['d'][1] * b['d'][0]
        if abs(den) < 0.2: return None
        t = ((b['c'] - a['c'])[0] * b['d'][1] - (b['c'] - a['c'])[1] * b['d'][0]) / den; return a['c'] + a['d'] * t
    def proj(i, p): return i['c'] + i['d'] * ((p - i['c']) @ i['d'])
    def end_line(xy, at_end):
        if len(xy) < 4: return None
        e, o_ = (xy[-1], xy[-4]) if at_end else (xy[0], xy[3]); tg = (e - o_) if at_end else (o_ - e); tg = tg / max(np.hypot(*tg), 1e-9)
        return dict(c=e, d=tg)
    for fc in faces:
        it = fc['items']; m = len(it); nodes = []
        def nbr_dir(S_, into):
            if not (S_['t'] == 'S' and S_.get('fit') and S_.get('axis')): return None
            v = S_['pts'][-1] - S_['pts'][0]; d = S_['d'] * (1 if S_['d'] @ v >= 0 else -1); return d
        def mk(k):
            c_ = it[k]; A_, N_ = it[k - 1], it[(k + 1) % len(it)]; di = nbr_dir(A_, True); do = nbr_dir(N_, False)
            Pp = c_['pts']; sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(Pp, axis=0).T))]
            if di is not None:
                v = Pp[min(np.searchsorted(sl_, 2.0), len(Pp) - 1)] - Pp[0]
                if abs(turn(di, v / max(np.hypot(*v), 1e-9))) > 25: di = None
            if do is not None:
                v = Pp[-1] - Pp[max(np.searchsorted(sl_, sl_[-1] - 2.0), 0)]
                if abs(turn(v / max(np.hypot(*v), 1e-9), do)) > 25: do = None
            return make_curve(c_, fc['sgn'], OFF, di, do)
        for k_ in range(m):
            if it[k_]['t'] == 'C': it[k_]['cxy'] = mk(k_)
        # micro-jogs: a short axis stub (<1.6 mm) between a curve and an axis edge is the curve running into that edge, not a feature
        chg_ = True
        while chg_ and len(it) > 4:
            chg_ = False; mm_ = len(it)
            for k_ in range(mm_):
                s_, A_, N_ = it[k_], it[k_ - 1], it[(k_ + 1) % mm_]
                if not (s_['t'] == 'S' and s_.get('axis') and float(np.sum(np.hypot(*np.diff(s_['pts'], axis=0).T))) < 1.6): continue
                if A_['t'] == 'C' and N_['t'] == 'S' and N_.get('fit') and N_.get('axis') and N_['axis'] != s_['axis'] and 'cxy' in A_:
                    L_ = end_line(A_['cxy'], True); q_ = inter(L_, N_) if L_ is not None else None
                    if q_ is not None and np.hypot(*(q_ - L_['c'])) < 2.2 and (q_ - L_['c']) @ L_['d'] > 0:
                        it.pop(k_); chg_ = True; say('face %d: micro-jog stub removed' % fc['id']); break
                if N_['t'] == 'C' and A_['t'] == 'S' and A_.get('fit') and A_.get('axis') and A_['axis'] != s_['axis'] and 'cxy' in N_:
                    L_ = end_line(N_['cxy'], False); q_ = inter(L_, A_) if L_ is not None else None
                    if q_ is not None and np.hypot(*(q_ - L_['c'])) < 2.2 and (q_ - L_['c']) @ L_['d'] < 0:
                        it.pop(k_); chg_ = True; say('face %d: micro-jog stub removed' % fc['id']); break
        # laser start/stop jogs: curve end, 1-2 short pieces (<4.5 mm in all), then an axis edge lying within 0.9 mm of the curve end -> the curve simply joins that edge
        def plen2(p): return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
        chg_ = True
        while False and chg_ and len(it) > 5:
            chg_ = False; mm_ = len(it)
            for k_ in range(mm_):
                A_ = it[k_]
                if A_['t'] != 'C' or 'cxy' not in A_: continue
                for nsh in (1, 2):
                    if nsh + 2 > mm_: break
                    sh = [it[(k_ + 1 + q) % mm_] for q in range(nsh)]; N_ = it[(k_ + 1 + nsh) % mm_]
                    if not all(x['t'] == 'S' and plen2(x['pts']) < 3.0 for x in sh) or sum(plen2(x['pts']) for x in sh) >= 4.5: continue
                    if not (N_['t'] == 'S' and N_.get('fit') and N_.get('axis')): continue
                    e_ = A_['cxy'][-1]; dist = abs((e_ - N_['c']) @ np.array([-N_['d'][1], N_['d'][0]]))
                    if dist < 0.9 and sh[0].get('axis') == N_['axis']:
                        for x in sh: it.remove(x)
                        N_['jogfix'] = 'e'; chg_ = True; say('face %d: laser jog (%d pieces) merged into the arc end' % (fc['id'], nsh)); break
                if chg_: break
                # mirrored case: axis edge, jog, curve
            if chg_: continue
            for k_ in range(mm_):
                B_ = it[k_]
                if B_['t'] != 'C' or 'cxy' not in B_: continue
                for nsh in (1, 2):
                    if nsh + 2 > mm_: break
                    sh = [it[(k_ - 1 - q) % mm_] for q in range(nsh)]; N_ = it[(k_ - 1 - nsh) % mm_]
                    if not all(x['t'] == 'S' and plen2(x['pts']) < 3.0 for x in sh) or sum(plen2(x['pts']) for x in sh) >= 4.5: continue
                    if not (N_['t'] == 'S' and N_.get('fit') and N_.get('axis')): continue
                    e_ = B_['cxy'][0]; dist = abs((e_ - N_['c']) @ np.array([-N_['d'][1], N_['d'][0]]))
                    if dist < 0.9 and sh[0].get('axis') == N_['axis']:
                        for x in sh: it.remove(x)
                        B_['jogfix'] = 's'; chg_ = True; say('face %d: laser jog (%d pieces) merged into the arc start' % (fc['id'], nsh)); break
                if chg_: break
        m = len(it)
        for k in range(m):
            A_, B_ = it[k - 1], it[k]; raw = fc['V'][B_['v0']]
            fa = A_['t'] == 'S' and A_['fit']; fb = B_['t'] == 'S' and B_['fit']
            if fa and fb:
                p = inter(A_, B_); p = p if p is not None and np.hypot(*(p - raw)) < 2.5 else proj(B_, raw)
            elif fb:
                p = proj(B_, raw)
                if B_.get('jogfix') == 'e' and A_['t'] == 'C': p = proj(B_, A_['cxy'][-1])
                if A_['t'] == 'C':
                    if A_.get('arc') and A_.get('cen') is not None:
                        qs = line_circle(B_, A_['cen'], A_['rad'])
                        if qs is not None:
                            q_ = min(qs, key=lambda z: np.hypot(*(z - A_['cxy'][-1])))
                            if np.hypot(*(q_ - A_['cxy'][-1])) < 2.5: p = q_; trim_arc(A_, q_, True)
                    L_ = end_line(A_['cxy'], True)
                    if L_ is not None and abs(L_['d'][0] * B_['d'][1] - L_['d'][1] * B_['d'][0]) > 0.26:
                        q_ = inter(L_, B_)
                        if q_ is not None and np.hypot(*(q_ - L_['c'])) < 1.8 and (q_ - L_['c']) @ L_['d'] > 0 and (q_ - p) @ B_['d'] < 0.05: p = q_; A_['ext_e'] = True   # only extend outward (sharpen), never pull a spike apex back
                    elif L_ is not None: A_['wl_e'] = 4.0   # tangent junction: spread the small lateral correction over 4 mm instead of a visible kink
            elif fa:
                p = proj(A_, raw)
                if B_.get('jogfix') == 's' and B_['t'] == 'C': p = proj(A_, B_['cxy'][0])
                if B_['t'] == 'C':
                    if B_.get('arc') and B_.get('cen') is not None:
                        qs = line_circle(A_, B_['cen'], B_['rad'])
                        if qs is not None:
                            q_ = min(qs, key=lambda z: np.hypot(*(z - B_['cxy'][0])))
                            if np.hypot(*(q_ - B_['cxy'][0])) < 2.5: p = q_; trim_arc(B_, q_, False)
                    L_ = end_line(B_['cxy'], False)
                    if L_ is not None and abs(L_['d'][0] * A_['d'][1] - L_['d'][1] * A_['d'][0]) > 0.26:
                        q_ = inter(L_, A_)
                        if q_ is not None and np.hypot(*(q_ - L_['c'])) < 1.8 and (q_ - L_['c']) @ L_['d'] < 0 and (q_ - p) @ A_['d'] > -0.05: p = q_; B_['ext_s'] = True
                    elif L_ is not None: B_['wl_s'] = 4.0
            elif A_['t'] == 'C' and B_['t'] == 'C':
                p = (A_['cxy'][-1] + B_['cxy'][0]) / 2
                L1, L2 = end_line(A_['cxy'], True), end_line(B_['cxy'], False)
                if L1 is not None and L2 is not None and abs(L1['d'][0] * L2['d'][1] - L1['d'][1] * L2['d'][0]) > 0.26 and A_ is not B_:
                    q_ = inter(L1, L2)
                    if q_ is not None and np.hypot(*(q_ - L1['c'])) < 1.8 and np.hypot(*(q_ - L2['c'])) < 1.8 and (q_ - L1['c']) @ L1['d'] > 0 and (q_ - L2['c']) @ L2['d'] < 0:
                        p = q_; A_['ext_e'] = True; B_['ext_s'] = True
            else: p = raw.copy()
            nodes.append(p)
        poly = []; kp = []; kc = []
        for k in range(m):
            a, b = nodes[k], nodes[(k + 1) % m]; B_ = it[k]
            if B_['t'] == 'S':
                poly.append(a); kp.append(bool(B_.get('raw')) or bool(it[k - 1].get('raw'))); kc.append(False)
            else:
                xy = B_['cxy']
                # an arc meets its straight neighbour at the rim, not blended over 1.5 mm into an S
                wls_ = 0.35 if B_.get('arc') else B_.get('wl_s', 1.5); wle_ = 0.35 if B_.get('arc') else B_.get('wl_e', 1.5)
                s3 = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]; w0 = np.exp(-s3 / wls_)[:, None]; w1 = np.exp(-(s3[-1] - s3) / wle_)[:, None]
                if B_.get('ext_s'): w0 = w0 * 0; poly.append(a); kp.append(False); kc.append(False)
                if B_.get('ext_e'): w1 = w1 * 0
                xy = xy + (a - xy[0]) * w0 + (b - xy[-1]) * w1
                add_ = list(xy if B_.get('ext_e') else xy[:-1]); poly += add_; kp += [False] * len(add_); kc += [True] * len(add_)
        fc['poly'] = np.array(poly)
        # final cleanup: remove scan wobble / 0.1-0.3 mm jogs on straight and slanted runs; corners, real ledges (>0.35 mm) stay; traced teeth ('raw' pieces) are kept as they are
        SIMP = float(__import__('os').environ.get('SIMP', '0.15'))
        CSIMP = float(__import__('os').environ.get('CURVE_SIMP', '0.03'))
        if max(SIMP, CSIMP) > 0 and len(poly) > 8:
            P_ = np.array(poly); kp_ = np.array(kp); kc_ = np.array(kc); n0_ = len(P_)
            ap_ = simplify_contour(P_, kc_, kp_, SIMP, CSIMP)
            if len(ap_) >= 4: fc['poly'] = ap_; say('face %d: contour simplified %d -> %d vertices (eps %.2f mm)' % (fc['id'], n0_, len(ap_), SIMP))
            if kc_.any(): say('face %d: smooth curve runs simplified at eps %.2f mm' % (fc['id'], CSIMP))
            # stop-teeth / micro-features: where the raw scan contour leaves the simplified outline by >TOOTH mm over a short stretch, trace the raw contour there (eps 0.10)
            TOOTH = float(__import__('os').environ.get('TOOTH', '0'))
            Craw = np.asarray(fc['C'], float) if TOOTH > 0 and fc.get('C') is not None else None
            if Craw is not None and len(Craw) > 20 and len(fc['poly']) >= 4:
                nt_ = 0; ban_ = np.zeros(len(Craw), bool)
                for _ in range(40):
                    A_ = fc['poly']; cl_ = np.r_[A_, A_[:1]]; sl_ = np.r_[0, np.cumsum(np.hypot(*np.diff(cl_, axis=0).T))]
                    dn_ = np.arange(0, sl_[-1], 0.05); Ad = np.c_[np.interp(dn_, sl_, cl_[:, 0]), np.interp(dn_, sl_, cl_[:, 1])]
                    dC_ = cKDTree(Ad).query(Craw)[0]; hit = np.nonzero((dC_ > TOOTH) & ~ban_)[0]
                    if not len(hit): break
                    # cluster contiguous (cyclic) indices, pick the worst
                    cls_ = []; 
                    for i_ in hit:
                        if cls_ and i_ - cls_[-1][-1] <= 15: cls_[-1].append(i_)
                        else: cls_.append([i_])
                    cls_ = [c_ for c_ in cls_ if len(c_) >= 3]
                    if not cls_: break
                    c_ = max(cls_, key=lambda c_: dC_[c_].max()); s_, e_ = c_[0], c_[-1]; N_ = len(Craw)
                    s_ -= 25; e_ += 25
                    seg = Craw[np.arange(s_ - 1, e_ + 2) % N_]
                    ban_[np.arange(c_[0] - 5, c_[-1] + 6) % N_] = True
                    if np.sum(np.hypot(*np.diff(seg, axis=0).T)) > 9.0: continue      # long deviation = not a tooth, leave it
                    dpp = cv2.approxPolyDP(seg.astype(np.float32).reshape(-1, 1, 2), 0.12, False).reshape(-1, 2).astype(float)
                    tA = cKDTree(A_); i_s = int(tA.query(seg[0])[1]); i_e = int(tA.query(seg[-1])[1]); n_ = len(A_)
                    Ar = np.roll(A_, -i_s, axis=0); ie = (i_e - i_s) % n_
                    if ie == 0: continue
                    new_ = np.r_[dpp, Ar[ie + 1:]]
                    if len(new_) < 4: continue
                    fc['poly'] = new_; nt_ += 1
                if nt_: say('face %d: %d small teeth/ledges traced from the raw contour' % (fc['id'], nt_))
    # ---------- mirror symmetry per part: keep the cleaner half and mirror it ----------
    from scipy.optimize import linear_sum_assignment
    def dense(P, step):
        cl = np.r_[P, P[:1]]; sl = np.r_[0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
        tt = np.arange(0, sl[-1], step); return np.c_[np.interp(tt, sl, cl[:, 0]), np.interp(tt, sl, cl[:, 1])]
    def find_axis(P, axis):
        T = cKDTree(dense(P, 0.1)); S = dense(P, 0.4); c0 = (P[:, axis].min() + P[:, axis].max()) / 2; best = None
        for c in np.arange(c0 - 5, c0 + 5.01, 0.05):
            Mi = S.copy(); Mi[:, axis] = 2 * c - Mi[:, axis]; d, _ = T.query(Mi); sc = float(np.mean(np.minimum(d, 0.5)))
            if best is None or sc < best[0]: best = (sc, c, np.mean(d < 1.0), np.percentile(d, 95), float(d.max()), float(np.mean(d > 0.45)))
        if __import__('os').environ.get('DBGA'):
            for c in (-198.25, -198.5):
                Mi = S.copy(); Mi[:, axis] = 2 * c - Mi[:, axis]; d, _ = T.query(Mi); print('DBGA axis', axis, c, 'median %.3f mean %.3f p95 %.3f' % (np.median(d), d.mean(), np.percentile(d, 95)))
        return best
    def mirror_pt(Q, axis, c):
        Q = np.array(Q, float); Q[..., axis] = 2 * c - Q[..., axis]; return Q
    def mirror_half(P, axis, c):
        n = len(P); side = P[:, axis] >= c; seq = []
        for i in range(n):
            a_, b_ = P[i], P[(i + 1) % n]; seq.append((a_, bool(side[i]), False))
            if side[i] != side[(i + 1) % n]:
                x = a_ + (b_ - a_) * ((c - a_[axis]) / (b_[axis] - a_[axis])); x[axis] = c; seq.append((x, None, True))
        ci = [k for k, q in enumerate(seq) if q[2]]
        if len(ci) < 2 or len(ci) % 2: return None, 'crossings %d' % len(ci)
        seq = seq[ci[0]:] + seq[:ci[0]]; ci = [k for k, q in enumerate(seq) if q[2]]; runs = []
        for k in range(len(ci)):
            i0, i1 = ci[k], ci[(k + 1) % len(ci)]; seg = seq[i0:i1 + 1] if i1 > i0 else seq[i0:] + seq[:1]
            pts = np.array([q[0] for q in seg]); sd = [q[1] for q in seg if q[1] is not None]
            runs.append(dict(pts=pts, side=sd[0] if sd else True))
        o = 1 - axis; Rr = [r for r in runs if r['side']]; Ll = [r for r in runs if not r['side']]
        if len(Rr) != len(Ll): return None, 'unbalanced runs'
        cost = np.zeros((len(Rr), len(Ll)))
        for i, r in enumerate(Rr):
            for j, l in enumerate(Ll):
                r0, r1, l0, l1 = r['pts'][0][o], r['pts'][-1][o], l['pts'][0][o], l['pts'][-1][o]
                cost[i, j] = min(abs(l0 - r0) + abs(l1 - r1), abs(l0 - r1) + abs(l1 - r0))
        ri, ci_ = linear_sum_assignment(cost)
        if cost[ri, ci_].max() > 2.0: return None, 'halves do not pair (cost %.1f)' % cost[ri, ci_].max()
        partner = {}
        for i, j in zip(ri, ci_): partner[id(Rr[i])] = Ll[j]; partner[id(Ll[j])] = Rr[i]
        nR = sum(len(r['pts']) for r in Rr); nL = sum(len(l['pts']) for l in Ll); keep_side = nR <= nL
        out = []; tags = []
        for r in runs:
            if r['side'] == keep_side:
                Mp = mirror_pt(partner[id(r)]['pts'], axis, c); Dm = dense(np.r_[Mp, Mp[::-1][1:-1]], 0.05)
                pts, _ = blend_half_pts(r['pts'], Mp, Dm); tg = True
            else:
                pts = mirror_pt(partner[id(r)]['pts'], axis, c); tg = False
                if np.hypot(*(pts[0] - r['pts'][0])) > np.hypot(*(pts[-1] - r['pts'][0])): pts = pts[::-1]
            for q in pts: out.append(q); tags.append(tg)
        # merge duplicated axis points, prefer the kept side
        res = []
        for q, tg in zip(out, tags):
            if res and abs(q[axis] - c) < 1e-9 and abs(res[-1][0][axis] - c) < 1e-9 and np.hypot(*(q - res[-1][0])) < 0.6:
                if tg and not res[-1][1]: res[-1] = (q, tg)
                continue
            if res and np.hypot(*(q - res[-1][0])) < 1e-6: continue
            res.append((q, tg))
        if len(res) > 1 and abs(res[0][0][axis] - c) < 1e-9 and abs(res[-1][0][axis] - c) < 1e-9 and np.hypot(*(res[0][0] - res[-1][0])) < 0.6: res.pop()
        return np.array([q for q, _ in res]), ('kept %s half' % ('upper/right' if keep_side else 'lower/left'))
    # ---------- xline clean: short jogs/bumps/kinks between two long slanted straight edges -> intersection of those edges ----------
    def _sd(p, a, b):
        ab = b - a; t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1); return np.hypot(*(p - (a + t * ab)))
    def xline_clean(P):
        P = [np.array(q, float) for q in P]; nfix = 0
        changed = True
        while changed and len(P) > 6:
            changed = False; n = len(P)
            for k in (1, 2, 3, 4, 5, 6):
                for s0 in range(n):
                    ia, s, t, ib = (s0 - 1) % n, s0, (s0 + k) % n, (s0 + k + 1) % n
                    A0, A1, B0, B1 = P[ia], P[s], P[t], P[ib]
                    la, lb = np.hypot(*(A1 - A0)), np.hypot(*(B1 - B0))
                    run = [P[(s0 + j) % n] for j in range(k + 1)]
                    rl = [np.hypot(*(run[j + 1] - run[j])) for j in range(k)]
                    small = (not os.environ.get('XSMALL')) is False and k <= 3 and la >= 5.5 and lb >= 5.5 and max(rl) <= 5.0 and sum(rl) <= 11.0
                    big = la >= 25 and lb >= 25 and sum(rl) <= 30.0
                    if not (small or big): continue
                    if _axis(A1 - A0) or _axis(B1 - B0): continue
                    da, db = (A1 - A0) / la, (B1 - B0) / lb
                    cr = da[0] * db[1] - da[1] * db[0]
                    if abs(math.degrees(math.asin(np.clip(cr, -1, 1)))) > 45 or da @ db < 0: continue
                    lim = 1.6 if small else 1.2
                    if abs(cr) < 0.14 and not small: continue
                    if abs(cr) < 0.14:  # near-collinear: put both ends on one line, drop the jog
                        Q = np.array([A0, A1, B0, B1]); c = Q.mean(0); u_ = np.linalg.svd(Q - c)[2][0]
                        pr = lambda q: c + ((q - c) @ u_) * u_
                        newv = [pr(A1), pr(B0)]
                    else:
                        tt = ((B0 - A0)[0] * db[1] - (B0 - A0)[1] * db[0]) / cr; X = A0 + tt * da
                        u = (X - B0) @ db
                        ex = 6.0 if small else sum(rl) + 3.0
                        if tt < la * 0.5 or tt > la + ex or u < -ex or u > lb * 0.6: continue
                        newv = [X]
                    path = [A1] + newv + [B1 if len(newv) == 1 else B0]
                    dev = max(min(_sd(q, path[j], path[j + 1]) for j in range(len(path) - 1)) for q in run)
                    if dev > lim: continue
                    if len(newv) == 2 and k == 1 and max(np.hypot(*(newv[0] - A1)), np.hypot(*(newv[1] - B0))) < 0.03: continue
                    idx = [(s0 + j) % n for j in range(k + 1)]
                    for j in idx[1:]: P[j] = None
                    P[idx[0]] = newv[0]
                    if len(newv) == 2: P[idx[1] if False else idx[0]] = newv[0]; P[idx[-1]] = newv[1]
                    P = [q for q in P if q is not None]; nfix += 1; changed = True; break
                if changed: break
        return np.array(P), nfix
    for fc in faces:
        Q, nf = (fc['poly'], 0) if os.environ.get('NOJOG') else jog_refine(fc['poly'], fc['C'])
        if nf: fc['poly'] = Q; say('face %d: %d jog connector(s) refit as their own straight lines' % (fc['id'], nf))
    for fc in faces:
        Q, nf = (fc['poly'], 0) if os.environ.get('NOXL') else xline_clean(fc['poly'])
        if nf: fc['poly'] = Q; say('face %d: %d short jogs/kinks replaced by intersection of the neighbouring straight edges' % (fc['id'], nf))
    for fc in faces:
        Q, nf = step_clean(fc['poly'])
        if nf: fc['poly'] = Q; say('face %d: %d diagonal connector(s) turned into a crisp step' % (fc['id'], nf))
    for fc in faces:
        P = fc['poly'].copy(); done = []
        if fc['id'] in KEPT_T: say('face %d: has a genuinely slanted short edge, so it is not mirrored' % fc['id']); continue
        for axis in (0, 1):
            sc, c, frac, p95, dmx, f45 = find_axis(P, axis)
            if os.environ.get('DBGDM'): print('DM face %d axis %d frac %.2f p95 %.2f dmax %.2f f45 %.4f' % (fc['id'], axis, frac, p95, dmx, f45))
            if not (frac >= 0.85 and sc < 0.4 and p95 < 1.0 and (f45 < 0.01 or (f45 < 0.025 and p95 < 0.3 and dmx < 1.0))): done.append(('no %s-symmetry (%.0f%% match, p95 %.2f)' % ('x' if axis == 0 else 'y', 100 * frac, p95))); continue
            c = round(c / STEP) * STEP; Q, why = mirror_half(P, axis, c)
            if Q is None: done.append('%s-axis %.2f: not applied (%s)' % ('x' if axis == 0 else 'y', c, why)); continue
            P = Q; done.append('%s-axis at %.2f mm (%.0f%% matched, 95%% dist %.2f mm): %s' % ('x' if axis == 0 else 'y', c, 100 * frac, p95, why)); fc.setdefault('axes', []).append((axis, c))
        fc['poly'] = P; say('face %d symmetry: %s' % (fc['id'], '; '.join(done)))
    # ---------- fidelity pass: where an edge strays >FID mm from the measured contour, re-trace that stretch ----------
    FID = float(os.environ.get('FID', 99))
    for fc in faces:
        if fc.get('axes'): continue
        P = fc['poly']; C = fc['C']; tC = cKDTree(C); newP = []; nfix = 0; n = len(P)
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]; newP.append(a)
            L = np.hypot(*(b - a))
            if L < 0.8: continue
            S = np.array([a + (b - a) * t for t in np.linspace(0, 1, max(int(L / 0.2), 2))])
            d, ci = tC.query(S)
            if d[2:-2].max() <= FID if len(d) > 5 else True: continue
            ia, ib = tC.query(a)[1], tC.query(b)[1]
            nC = len(C); fw = (ib - ia) % nC
            seg = np.array([C[(ia + k) % nC] for k in range(fw + 1)]) if fw < nC / 2 else None
            if seg is None or len(seg) < 4: continue
            if np.hypot(*(seg[0] - a)) > 0.6 or np.hypot(*(seg[-1] - b)) > 0.6: continue
            ap = cv2.approxPolyDP(seg.astype(np.float32).reshape(-1, 1, 2), 0.12, False).reshape(-1, 2)
            if len(ap) <= 2: continue
            newP.extend(list(ap[1:-1])); nfix += 1
        if nfix:
            fc['poly'] = np.array(newP); say('face %d: %d edges re-traced from the measured contour (deviation > %.2f mm)' % (fc['id'], nfix, FID))
    for fc in faces:
        fc['poly'], ns = sliver_clean(fc['poly'])
        if ns: say('face %d: %d needle/sliver(s) removed' % (fc['id'], ns))
    # ---------- holes: smooth, texture-free regions inside parts (through windows) ----------
    holes = extract_holes(g, SC, faces, pxc, to_mm, say=say)
    # ---------- tabs: places where the burnt line is missing ----------
    tabs, longgaps = extract_tabs(g, faces, A, to_mm, to_px, say=say)
    # ---------- DXF ----------
    R = lambda P: snap_points(P, STEP)
    ents = []
    for fc in faces: ents.append(('CUT', dedup_points(R(fc['poly'])), True))
    for h in holes: ents.append(('HOLES', R(h), True))
    for t in tabs:
        a, b = R(t[1]), R(t[2])
        if np.hypot(*(a - b)) < 0.05: b = a + [0.05, 0]
        ents.append(('TABS', np.array([a, b]), False))
    if not no_crosses:
        for cc in (to_mm(A['a'])[0], to_mm(A['b'])[0]):
            ents += [('REF', R(np.array([cc + [-2.5, 0], cc + [2.5, 0]])), False), ('REF', R(np.array([cc + [0, -2.5], cc + [0, 2.5]])), False)]
    dxf(out + '/' + prefix + '.dxf', [('CUT', 7), ('HOLES', 3), ('TABS', 1), ('REF', 5)], ents)
    say('DXF written: %d closed CUT contours, %d holes, %d tabs' % (len(faces), len(holes), len(tabs)))
    verify_faces(faces, A, R, to_px, SC, Y0, say=say)
    pickle.dump(dict(faces=faces, holes=holes, tabs=tabs, longgaps=longgaps, M=M, X0=X0, SC=SC), open(out + '/B.pkl', 'wb'))
    # data for the interactive contour editor (scan2dxf_fix): measured pixel contour of every face in DXF mm + half-size scan as background
    try:
        save_s2d(out + '/' + prefix + '.s2d', g, SC=SC, M=M, X0=X0, OFF=OFF, SX=SX, SY=SY,
                 ids=[f_['id'] for f_ in faces0],
                 contours={f_['id']: to_mm(pxc[f_['id']]) for f_ in faces0})
    except Exception as e_:
        print('editor data not saved:', e_)
    open(out + '/' + prefix + '_report.txt', 'w', encoding='utf-8').write('\n'.join(rep))
    # ---------- overlay ----------
    render_overlay(out, prefix, g, faces, holes, tabs, longgaps, to_px, R, SC, say=say)



def convert(scan, outdir, name=None, ruler_mm=100.0, kerf=0.0, t_lo=None, t_hi=None, overlay=True, debug=False, mode='auto',
            sx=1.0, sy=1.0, fallback_dpi=None):
    """scan image -> outdir/NAME.dxf (+ NAME_overlay.png). Returns the DXF path."""
    global rep, LAST_MODE
    for axis, val in (('sx', sx), ('sy', sy)):
        try: v = float(val)
        except (TypeError, ValueError): raise ValueError('%s must be a positive number, got %r' % (axis, val))
        if not (math.isfinite(v) and v > 0): raise ValueError('%s must be a positive finite number, got %r' % (axis, val))
        if axis == 'sx': sx = v
        else: sy = v
    if fallback_dpi is not None:
        try: fd = float(fallback_dpi)
        except (TypeError, ValueError): raise ValueError('fallback_dpi must be a positive finite number, got %r' % (fallback_dpi,))
        if not (math.isfinite(fd) and fd > 0): raise ValueError('fallback_dpi must be a positive finite number, got %r' % (fallback_dpi,))
        fallback_dpi = fd
    def stage_a(fn):
        # pass ``say`` only when the stage accepts it: test doubles and older hooks keep the legacy 3-argument call
        kwargs = {}
        if 'say' in inspect.signature(fn).parameters:
            kwargs['say'] = say
        if fallback_dpi is not None:
            kwargs['fallback_dpi'] = fallback_dpi
        return fn(scan, work, ruler_mm, **kwargs)
    prev_t_lo = os.environ.get('T_LO')
    prev_t_hi = os.environ.get('T_HI')
    rep = []
    name = name or os.path.splitext(os.path.basename(scan))[0]
    os.makedirs(outdir, exist_ok=True)
    work = os.path.join(outdir, '_work') if debug else tempfile.mkdtemp(prefix='s2d_')
    os.makedirs(work, exist_ok=True)
    try:
        if t_lo is not None: os.environ['T_LO'] = str(t_lo)
        else: os.environ.pop('T_LO', None)
        if t_hi is not None: os.environ['T_HI'] = str(t_hi)
        else: os.environ.pop('T_HI', None)
        if mode == 'auto':
            lines_err = None; mode_ = None
            try:
                stage_a(run); mode_ = 'lines'
                # a real template has at least one large part; wood texture / shadows give only tiny specks (all < ~110 mm2)
                with open(work + '/A.pkl', 'rb') as f_:
                    big_ = max([f_['area'] for f_ in pickle.load(f_)['faces']] or [0.0])
                if big_ < MIN_PART_MM2: lines_err = 'only tiny regions found (largest %.0f mm2)' % big_
            except SystemExit as e_:
                lines_err = str(e_)
            if lines_err is not None:
                print('line mode failed (%s) -> trying silhouette mode' % lines_err)
                try: stage_a(silhouette_A); mode_ = 'silhouette'
                except SystemExit:
                    if mode_ != 'lines': raise      # lines mode did not work either: report the error
        else:
            mode_ = mode
            if mode_ == 'lines': stage_a(run)
            if mode_ == 'silhouette': stage_a(silhouette_A)
        LAST_MODE = mode_
        rep = []   # stage A diagnostics are printed but stay out of the report, exactly as before
        try:
            main(scan, work, name, kerf, SX=sx, SY=sy)
        except Exception as e_:
            if not os.path.isfile(os.path.join(work, name + '.dxf')): raise
            say('overlay step failed, keeping the DXF: %s' % e_)
        shutil.copy(os.path.join(work, name + '.dxf'), os.path.join(outdir, name + '.dxf'))
        if overlay:
            try: shutil.copy(os.path.join(work, name + '_overlay.png'), os.path.join(outdir, name + '_overlay.png'))
            except Exception as e_: say('overlay not copied: %s' % e_)
        try: shutil.copy(os.path.join(work, name + '_report.txt'), os.path.join(outdir, name + '_report.txt'))
        except Exception as e_: say('report not copied: %s' % e_)
        if os.path.isfile(os.path.join(work, name + '.s2d')):
            try: shutil.copy(os.path.join(work, name + '.s2d'), os.path.join(outdir, name + '.s2d'))
            except Exception as e_: say('editor data not copied: %s' % e_)
    finally:
        if prev_t_lo is None: os.environ.pop('T_LO', None)
        else: os.environ['T_LO'] = prev_t_lo
        if prev_t_hi is None: os.environ.pop('T_HI', None)
        else: os.environ['T_HI'] = prev_t_hi
        if not debug: shutil.rmtree(work, ignore_errors=True)
    return os.path.join(outdir, name + '.dxf')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='scan of laser-cut templates -> DXF')
    ap.add_argument('scan'); ap.add_argument('-o', '--outdir', default='.'); ap.add_argument('--name')
    ap.add_argument('--ruler-mm', type=float, default=100.0, help='distance between the two reference crosses, mm')
    ap.add_argument('--kerf', type=float, default=0.0, help='extra inward offset of the contour, mm')
    ap.add_argument('--t-lo', type=int); ap.add_argument('--t-hi', type=int)
    ap.add_argument('--mode', choices=['auto', 'lines', 'silhouette'], default='auto', help='lines = burnt outlines in a template; silhouette = parts already pushed out'); ap.add_argument('--no-overlay', action='store_true'); ap.add_argument('--debug', action='store_true')
    ap.add_argument('--fallback-dpi', type=float, default=None, help='use this DPI when the reference crosses are missing (opt-in)')
    a = ap.parse_args()
    print('DXF:', convert(a.scan, a.outdir, a.name, a.ruler_mm, a.kerf, a.t_lo, a.t_hi, not a.no_overlay, a.debug, a.mode, fallback_dpi=a.fallback_dpi))
