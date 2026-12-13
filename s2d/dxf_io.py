"""Image, DXF, ``.s2d`` and overlay I/O helpers extracted from ``scan2dxf``.

Everything here is independent of the engine's module-level state: paths, data
and callbacks are passed in explicitly, so the module can be imported and
unit-tested on its own.
"""

import os

import cv2
import numpy as np

STEP = 0.05        # DXF coordinate grid, mm
DEDUP_MM = 0.04    # vertices closer than this are duplicates


def imread_u(path, flag=cv2.IMREAD_GRAYSCALE):
    """cv2.imread that also works for non-ASCII paths (Windows)."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, flag) if buf.size else None


def imwrite_u(path, img):
    ok, enc = cv2.imencode(os.path.splitext(path)[1] or '.png', img)
    if ok:
        enc.tofile(path)
    return ok


def snap_points(P, step=STEP):
    """Round points onto the DXF grid (0.05 mm by default)."""
    return np.round(np.asarray(P) / step) * step


def dedup_points(p, tol=DEDUP_MM):
    """Drop vertices closer than ``tol`` to their predecessor; drop a closing vertex that repeats the first."""
    o = [p[0]]
    for q in p[1:]:
        if np.hypot(*(q - o[-1])) > tol:
            o.append(q)
    if np.hypot(*(o[0] - o[-1])) < tol:
        o.pop()
    return np.array(o)


def dxf(path, layers, ents):
    """Write an R12 DXF (AC1009, millimetres) with one POLYLINE per entity."""
    o = ['0', 'SECTION', '2', 'HEADER', '9', '$ACADVER', '1', 'AC1009', '9', '$INSUNITS', '70', '4', '0', 'ENDSEC',
         '0', 'SECTION', '2', 'TABLES', '0', 'TABLE', '2', 'LTYPE', '70', '1', '0', 'LTYPE', '2', 'CONTINUOUS',
         '70', '0', '3', 'Solid line', '72', '65', '73', '0', '40', '0.0', '0', 'ENDTAB', '0', 'TABLE', '2', 'LAYER',
         '70', str(len(layers))]
    for nme, col in layers:
        o += ['0', 'LAYER', '2', nme, '70', '0', '62', str(col), '6', 'CONTINUOUS']
    o += ['0', 'ENDTAB', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES']
    for layer, pts, closed in ents:
        o += ['0', 'POLYLINE', '8', layer, '66', '1', '10', '0.0', '20', '0.0', '30', '0.0', '70', '1' if closed else '0']
        for q in pts:
            o += ['0', 'VERTEX', '8', layer, '10', '%.3f' % q[0], '20', '%.3f' % q[1], '30', '0.0']
        o += ['0', 'SEQEND', '8', layer]
    o += ['0', 'ENDSEC', '0', 'EOF']
    with open(path, 'w') as fh_:
        fh_.write('\n'.join(o) + '\n')


def save_s2d(path, g, SC, M, X0, OFF, SX, SY, ids, contours):
    """Save the interactive contour editor payload: calibration, half-size scan and mm contours."""
    with open(path, 'wb') as fh_:
        np.savez_compressed(
            fh_, SC=SC, M=M, X0=X0, OFF=OFF, SX=SX, SY=SY,
            bg=cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
            ids=np.asarray(ids),
            **{'c%d' % i: np.asarray(c, np.float32) for i, c in contours.items()},
        )


def render_overlay(out, prefix, g, faces, holes, tabs, longgaps, to_px, snap, SC, say=None):
    """Draw the red contour overlay (and optional ZOOMS crops) over the scan.

    A failure is reported through ``say`` (``print`` by default) and never stops the engine.
    """
    warn = print if say is None else say
    try:
        f3 = 5
        sm = cv2.cvtColor(cv2.resize(g, (g.shape[1] // f3, g.shape[0] // f3), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_GRAY2BGR)
        big = cv2.resize(sm, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        s = 2.0 / f3
        for fc in faces:
            cv2.polylines(big, [np.round(to_px(snap(fc['poly'])) * s).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
        for h in holes:
            cv2.polylines(big, [np.round(to_px(h) * s).astype(np.int32)], True, (255, 0, 0), 1, cv2.LINE_AA)
        for t in tabs:
            cv2.circle(big, tuple(np.round(to_px(t[4])[0] * s).astype(int)), 6, (0, 160, 0), 1, cv2.LINE_AA)
        for t in longgaps:
            cv2.circle(big, tuple(np.round(to_px(t[4])[0] * s).astype(int)), 9, (255, 0, 255), 1, cv2.LINE_AA)
        imwrite_u(out + '/' + prefix + '_overlay.png', big)
        for zi, z_ in enumerate([q for q in os.environ.get('ZOOMS', '').split(';') if q]):
            zx, zy = map(float, z_.split(','))
            cx, cy = np.round(to_px(np.array([zx, zy]))[0]).astype(int)
            hw = int(float(os.environ.get('ZW', 4.5)) * SC)
            crop = cv2.cvtColor(g[max(cy - hw, 0):cy + hw, max(cx - hw, 0):cx + hw], cv2.COLOR_GRAY2BGR)
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            for fc in faces:
                pp = (to_px(snap(fc['poly'])) - [max(cx - hw, 0), max(cy - hw, 0)]) * 3
                cv2.polylines(crop, [np.round(pp).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
            imwrite_u(out + '/zoom%d.png' % zi, crop)
    except Exception as e_:
        warn('overlay not created: %s' % e_)
