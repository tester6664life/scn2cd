"""Guards against solid-body WSLOT false positives and bevel-skewed frame measurement.

``cluster_axis_edges`` must only pair walls that enclose empty space, and
``measure_frame`` must ignore edges tilted more than ``FRAME_ANGLE_TOL_DEG`` so a
bevelled part edge cannot rotate the global shear matrix.
"""
import math
import pickle

import cv2
import numpy as np
import pytest

import scan2dxf
import s2d.edges as edges
import s2d.regularize as regularize

DPI = 600.0
SC = DPI / 25.4

# 60 x 30 mm plate with a 3.6 mm slot cut 10 mm down from the top edge and a
# 4.2 mm tenon protruding 4 mm above it.
TENON_POLY = np.array([(0, 0), (60, 0), (60, 30), (34.2, 30), (34.2, 34), (30, 34),
                       (30, 30), (13.6, 30), (13.6, 20), (10, 20), (10, 30), (0, 30)], float)
TENON_ONLY_POLY = np.array([(0, 0), (60, 0), (60, 30), (34.2, 30), (34.2, 34), (30, 34),
                            (30, 30), (0, 30)], float)


def _edge(v0, v1, poly):
    p0, p1 = poly[v0], poly[v1]
    axis = 'H' if abs(p1[1] - p0[1]) < 1e-9 else 'V'
    return dict(t='S', v0=v0, v1=v1, pts=np.array([p0, p1], float),
                len=float(np.hypot(*(p1 - p0))), fit=True, axis=axis,
                coord=float(p0[1] if axis == 'H' else p0[0]),
                d=(p1 - p0) / float(np.hypot(*(p1 - p0))), c=0.5 * (p0 + p1))


def _face(poly, fid=5):
    items = [_edge(k, (k + 1) % len(poly), poly) for k in range(len(poly))]
    return dict(id=fid, V=poly.copy(), C=poly.copy(), items=items, sgn=1)


def _point_test(poly):
    return lambda p: edges.is_inside(p, poly)


def test_the_fixture_contour_has_an_empty_slot_and_a_solid_tenon():
    inside = _point_test(TENON_POLY)

    assert not inside(np.array([11.8, 25.0]))     # middle of the 3.6 mm notch
    assert inside(np.array([32.1, 32.0]))         # middle of the 4.2 mm tenon


@pytest.mark.parametrize('as_mapping', [False, True])
def test_cluster_axis_edges_pairs_only_the_empty_slot(as_mapping):
    legacy = _face(TENON_POLY)
    regularize.cluster_axis_edges([legacy], say=lambda *a: None)
    assert sorted(round(s[3], 2) for s in legacy['slots']) == [3.6, 4.2]

    face = _face(TENON_POLY)
    test = _point_test(TENON_POLY)
    is_inside = {face['id']: test} if as_mapping else test

    wslot = regularize.cluster_axis_edges([face], say=lambda *a: None, is_inside=is_inside)

    assert len(face['slots']) == 1
    ax, _, _, width = face['slots'][0]
    assert ax == 'V'
    assert width == pytest.approx(3.6)
    assert wslot == pytest.approx(3.6)
    vcoords = [i['coord'] for i in face['items'] if i['axis'] == 'V']
    tenon = [c for c in vcoords if 25.0 < c < 40.0]
    assert len(tenon) == 2
    assert max(tenon) - min(tenon) == pytest.approx(4.2)


def test_cluster_axis_edges_reports_no_slot_for_a_lone_tenon():
    face = _face(TENON_ONLY_POLY)

    wslot = regularize.cluster_axis_edges([face], say=lambda *a: None,
                                          is_inside=_point_test(TENON_ONLY_POLY))

    assert face['slots'] == []
    assert wslot is None
    vcoords = sorted(i['coord'] for i in face['items'] if i['axis'] == 'V')
    tenon = [c for c in vcoords if 25.0 < c < 40.0]
    assert len(tenon) == 2
    assert tenon[1] - tenon[0] == pytest.approx(4.2)


def _crosses(img, xs, y, arm=80, half=10, color=(0, 0, 0)):
    for cx in xs:
        for angle in (0.0, math.pi / 2):
            u = np.array([math.cos(angle), math.sin(angle)])
            v = np.array([-u[1], u[0]])
            c = np.array([float(cx), float(y)])
            pts = np.array([c + u * arm + v * half, c + u * arm - v * half,
                            c - u * arm - v * half, c - u * arm + v * half])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), color)


def _tenon_scan():
    """600 dpi silhouette of the plate: 3.6 mm slot and 4.2 mm protruding tenon."""
    H = 30.0
    img = np.full((1900, 3600, 3), 255, np.uint8)
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    ox, oy = 700, 700
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC) for p in TENON_POLY], np.int32)
    cv2.fillPoly(img, [P], (60, 120, 180))
    return img


def test_synthetic_scan_keeps_the_tenon_at_its_measured_width(tmp_path):
    scan = tmp_path / 'tenon.png'
    assert scan2dxf.imwrite_u(str(scan), _tenon_scan())
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(str(scan), str(out), name='tenon', mode='silhouette', debug=True)

    assert dxf_path == str(out / 'tenon.dxf')
    report = (out / 'tenon_report.txt').read_text()
    slot_line = next(line for line in report.splitlines() if line.startswith('slot-like widths:'))
    assert slot_line.startswith('slot-like widths: 1 found; common slot width 3.')
    slot_width = float(slot_line.split('common slot width ')[1].split(' mm')[0])
    assert slot_width == pytest.approx(3.6, abs=0.15)

    with open(out / '_work' / 'B.pkl', 'rb') as fh:
        face = pickle.load(fh)['faces'][0]
    poly = face['poly']
    top = poly[poly[:, 1] > poly[:, 1].max() - 0.5]
    tenon_width = float(top[:, 0].max() - top[:, 0].min())
    assert tenon_width == pytest.approx(4.2, abs=0.15)
    assert [round(s[3], 1) for s in face['slots']] == [round(slot_width, 1)]


def _rotated_square(deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.array([[0, 0], [100, 0], [100, 80], [0, 80]], float) @ R.T


def test_measure_frame_recovers_a_small_tilt():
    ah, av = edges.measure_frame({1: _rotated_square(1.5)}, 0.0, 1.0, say=lambda *a: None)

    assert ah == pytest.approx(1.5, abs=0.05)
    assert av == pytest.approx(1.5, abs=0.05)


def _bevelled_shape():
    """A 0.5 deg near-axis frame with one long 4.0 deg bevel on top."""
    def unit(deg):
        a = math.radians(deg)
        return np.array([math.cos(a), math.sin(a)])

    p0 = np.array([0.0, 0.0])
    p1 = p0 + 200.0 * unit(0.5)
    p2 = p1 + 100.0 * unit(90.5)
    p3 = p2 + 300.0 * unit(184.0)
    return np.array([p0, p1, p2, p3])


def test_measure_frame_ignores_a_bevel_steeper_than_the_window():
    assert edges.FRAME_ANGLE_TOL_DEG == 2.5
    pxc = {1: _bevelled_shape()}

    ah, av = edges.measure_frame(pxc, 0.0, 1.0, say=lambda *a: None)

    assert ah == pytest.approx(0.5, abs=0.05)
    assert av == pytest.approx(0.5, abs=0.05)
    # the wider legacy window would have let the long bevel dominate the median
    wide, _ = edges.measure_frame(pxc, 0.0, 1.0, say=lambda *a: None, tol_deg=5.0)
    assert wide == pytest.approx(4.0, abs=0.05)
