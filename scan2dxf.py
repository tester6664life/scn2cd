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
    FRAME_ANGLE_TOL_DEG,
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
from s2d.regularize import (
    CLTOL,
    STEP,
    build_nodes_and_contour,
    clean_contours,
    cluster_axis_edges,
    is_slot_width,
    merge_collinear_and_corners,
    regularize_face,
    simplify_contour,
    symmetrize_contour,
)

LAST_MODE = None   # 'lines' or 'silhouette' after convert()
MIN_PART_MM2 = 600.0   # auto mode: line-mode result is trusted only if its largest part is at least this big

# ======================= stage B: edge fitting, corners, symmetry, tabs, holes, DXF =======================
rep = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); rep.append(s)

# Geometry acceptance bands and pure helpers live in s2d.geom and are re-exported here.
# Frame measurement and the per-face edge/notch/spline pipeline live in s2d.edges and are re-exported here.
# Axis clustering, node assembly, symmetry and sliver cleanup live in s2d.regularize and are re-exported here.

def main(img, out, prefix='template', KERF=0.0, SX=1.0, SY=1.0):
    A = pickle.load(open(out + '/A.pkl', 'rb'))
    SC = A['SC']
    lab = A['lab']
    Y0 = A['Y0']
    faces0 = A['faces']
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
    M = np.array([[math.cos(rh), -math.sin(rv)], [math.sin(rh), math.cos(rv)]])
    Minv = np.linalg.inv(M)

    def to_mm(P):
        q = (np.atleast_2d(P) - X0) @ Minv.T / SC
        return np.c_[q[:, 0] * SX, -q[:, 1] * SY]

    def to_px(Mm):
        Mm = np.atleast_2d(Mm)
        return (np.c_[Mm[:, 0] / SX, -Mm[:, 1] / SY] * SC) @ M.T + X0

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
    faces = []
    KEPT_T = set()
    is_inside = {}
    for f in [q for q in faces0 if q['area'] > 100]:
        C = to_mm(pxc[f['id']])
        piece = fit_face_pieces(f['id'], C, OFF, say=say, kept_t=KEPT_T)
        items = piece['items']
        faces.append(dict(id=f['id'], V=piece['V'], C=C, items=items, sgn=piece['sgn']))
        say('face %d: DP vertices %d, items %d (S %d, C %d, axis-fitted %d)' % (
            f['id'], piece['n'], len(items), sum(i['t'] == 'S' for i in items),
            sum(i['t'] == 'C' for i in items), sum(i.get('axis') is not None for i in items)))
        poly_px = pxc[f['id']].astype(np.float32)

        def face_inside(P, _poly=poly_px):
            q = to_px(np.atleast_2d(P))[0]
            return cv2.pointPolygonTest(_poly, (float(q[0]), float(q[1])), False) >= 0

        is_inside[f['id']] = face_inside

    # ---------- regularisation: axis clusters, nodes, symmetry, slivers ----------
    regularize_face(faces, OFF, KEPT_T, say=say, is_inside=is_inside)

    # ---------- holes: smooth, texture-free regions inside parts (through windows) ----------
    holes = extract_holes(g, SC, faces, pxc, to_mm, say=say)

    # ---------- tabs: places where the burnt line is missing ----------
    tabs, longgaps = extract_tabs(g, faces, A, to_mm, to_px, say=say)

    # ---------- DXF ----------
    def R(P):
        return snap_points(P, STEP)

    ents = []
    for fc in faces:
        ents.append(('CUT', dedup_points(R(fc['poly'])), True))
    for h in holes:
        ents.append(('HOLES', R(h), True))
    for t in tabs:
        a, b = R(t[1]), R(t[2])
        if np.hypot(*(a - b)) < 0.05:
            b = a + [0.05, 0]
        ents.append(('TABS', np.array([a, b]), False))
    if not no_crosses:
        for cc in (to_mm(A['a'])[0], to_mm(A['b'])[0]):
            ents += [('REF', R(np.array([cc + [-2.5, 0], cc + [2.5, 0]])), False),
                     ('REF', R(np.array([cc + [0, -2.5], cc + [0, 2.5]])), False)]
    dxf(out + '/' + prefix + '.dxf', [('CUT', 7), ('HOLES', 3), ('TABS', 1), ('REF', 5)], ents)
    say('DXF written: %d closed CUT contours, %d holes, %d tabs' % (len(faces), len(holes), len(tabs)))
    verify_faces(faces, A, R, to_px, SC, Y0, say=say)
    pickle.dump(dict(faces=faces, holes=holes, tabs=tabs, longgaps=longgaps, M=M, X0=X0, SC=SC),
                open(out + '/B.pkl', 'wb'))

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
            line_pkl = work + '/A_lines.pkl'
            big = 0.0; line_ok = False
            try:
                stage_a(run); mode_ = 'lines'
                shutil.copy(work + '/A.pkl', line_pkl)      # silhouette_A overwrites A.pkl; keep the line result for a fallback
                # a real template has at least one large part; wood texture / shadows give only tiny specks (all < ~110 mm2)
                with open(line_pkl, 'rb') as f_:
                    big = max([f_['area'] for f_ in pickle.load(f_)['faces']] or [0.0])
                line_ok = True
                if big < MIN_PART_MM2: lines_err = 'only tiny regions found (largest %.0f mm2)' % big
            except SystemExit as e_:
                lines_err = str(e_)
            if lines_err is not None:
                print('line mode failed (%s) -> trying silhouette mode' % lines_err)
                try:
                    stage_a(silhouette_A); mode_ = 'silhouette'
                    if line_ok:
                        # an empty or smaller silhouette is not an improvement: keep the line result
                        try:
                            with open(work + '/A.pkl', 'rb') as f_:
                                sfaces = pickle.load(f_)['faces']
                            sil_big = max([f_['area'] for f_ in sfaces] or [0.0])
                        except (OSError, EOFError, KeyError, TypeError, pickle.UnpicklingError):
                            sfaces, sil_big = [], 0.0
                        if not len(sfaces) or sil_big < big:
                            shutil.copy(line_pkl, work + '/A.pkl'); mode_ = 'lines'
                            print('silhouette result is empty/worse (%d faces, largest %.0f mm2) -> keeping line mode'
                                  % (len(sfaces), sil_big))
                except SystemExit:
                    if mode_ != 'lines': raise      # lines mode did not work either: report the error
                    if line_ok: shutil.copy(line_pkl, work + '/A.pkl')
        else:
            mode_ = mode
            if mode_ == 'lines': stage_a(run)
            if mode_ == 'silhouette': stage_a(silhouette_A)
        LAST_MODE = mode_
        rep = []   # stage A diagnostics are printed but stay out of the report, exactly as before
        dxf_work = os.path.join(work, name + '.dxf')
        try:
            main(scan, work, name, kerf, SX=sx, SY=sy)
        except Exception as e_:
            # a 0-byte DXF is not a result: only keep a DXF that was actually written
            if not os.path.exists(dxf_work) or os.path.getsize(dxf_work) == 0: raise
            say('overlay step failed, keeping the DXF: %s' % e_)
        shutil.copy(dxf_work, os.path.join(outdir, name + '.dxf'))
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
