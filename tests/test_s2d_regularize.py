"""Stage-B regularisation lives in ``s2d.regularize``.

The extraction must keep the engine's public surface and its output byte-identical, so
four synthetic 600 dpi conversions (a slotted plate with an interior hole and a tab, a
curved part with a semicircular notch and an angled step, a symmetric part, and a
silhouette scan) are pinned against fixtures captured from the pre-refactor ``main``.
"""
import math
from pathlib import Path

import cv2
import numpy as np

import scan2dxf
import s2d.regularize as regularize

DPI = 600.0
SC = DPI / 25.4
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_regularize'

MOVED = (
    'is_slot_width',
    'simplify_contour',
    'cluster_axis_edges',
    'merge_collinear_and_corners',
    'build_nodes_and_contour',
    'symmetrize_contour',
    'clean_contours',
    'regularize_face',
    'CLTOL',
    'STEP',
)


def _crosses(img, xs, y, arm=80, half=10, color=0):
    for cx in xs:
        for angle in (0.0, math.pi / 2):
            u = np.array([math.cos(angle), math.sin(angle)])
            v = np.array([-u[1], u[0]])
            c = np.array([float(cx), float(y)])
            pts = np.array([c + u * arm + v * half, c + u * arm - v * half,
                            c - u * arm - v * half, c - u * arm + v * half])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), color)


def _slotted_hole_tab_outline_mm():
    """52 x 30 mm plate with a 4 mm slot cut down from the top edge."""
    W, H = 52.0, 30.0
    return np.array([(0, 0), (W, 0), (W, H), (30, H), (30, H - 12),
                     (26, H - 12), (26, H), (0, H)], float)


def _slotted_hole_tab_scan():
    H = 30.0
    width, height, paper = 3600, 2200, 620
    wood, line, hole, shadow = 215, 90, 245, 120
    img = np.full((height, width), wood, np.uint8)
    img[:paper] = 255
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    ox, oy = 700, paper + 200
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC) for p in _slotted_hole_tab_outline_mm()], np.int32)
    cv2.polylines(img, [P], True, line, 5)
    gx, gy = int(ox + 40 * SC), int(oy + H * SC)
    img[gy - 4:gy + 4, gx - 14:gx + 14] = wood          # 1.2 mm tab gap in the bottom edge
    hx0, hx1 = int(ox + 8 * SC), int(ox + 20 * SC)      # 12 x 8 mm interior window
    hy0, hy1 = int(oy + 11 * SC), int(oy + 19 * SC)
    img[hy0:hy1, hx0:hx1] = hole
    cv2.rectangle(img, (hx0, hy0), (hx1, hy1), line, 4)
    band = int(round(0.9 * SC))
    img[hy1 - 4 - band:hy1 - 4, hx0 + 4:hx1 - 4] = shadow
    return img


def _curved_outline_mm():
    """46 x 34 mm part: a 0.8 mm stop ledge, an angled step, a semicircular notch,
    a fake staircase run and a bulging left arc carrying a small sharp tooth."""
    W, H = 50.0, 34.0
    pts = [(0.0, 0.0)]
    pts += [(10.0, 0.0), (10.0, 0.8), (18.0, 0.8), (18.0, 0.0), (W, 0.0)]
    pts += [(W, 6.0), (W - 3.0, 9.0), (W - 3.0, 21.0), (W, 24.0), (W, H)]
    ncx, nr = 27.0, 2.0
    x = W
    while x > ncx + nr:
        pts.append((x, H))
        x -= 0.4
    for ang in np.arange(0, 180.1, 6.0):
        a = math.radians(ang)
        pts.append((ncx + nr * math.cos(a), H - nr * math.sin(a)))
    x = ncx - nr
    while x > 6.0:
        pts.append((x, H))
        x -= 0.4
    sx, sy = 9.0, H
    for _ in range(4):
        sx -= 4.0
        pts.append((sx, sy))
        sy -= 1.3
        pts.append((sx, sy))
    pts.append((sx, sy))
    for i in range(1, 40):
        t = i / 40.0
        y = H * (1 - t)
        x = -3.0 * math.sin(math.pi * t)
        if 0.46 < t < 0.54:
            x -= 1.4
        pts.append((x, y))
    return np.array(pts, float)


def _curved_scan():
    H = 34.0
    width, height, paper = 3600, 2300, 620
    wood, line = 215, 90
    img = np.full((height, width), wood, np.uint8)
    img[:paper] = 255
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    ox, oy = 700, paper + 220
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC) for p in _curved_outline_mm()], np.int32)
    cv2.polylines(img, [P], True, line, 5)
    return img


def _symmetric_outline_mm():
    """40 x 28 mm plate with a centred 6 mm notch: mirror-symmetric about x = 20 mm."""
    W, H = 40.0, 28.0
    return np.array([(0, 0), (W, 0), (W, H), (26, H), (26, H - 6),
                     (14, H - 6), (14, H), (0, H)], float)


def _symmetric_scan():
    H = 28.0
    width, height, paper = 3400, 2100, 620
    wood, line = 215, 90
    img = np.full((height, width), wood, np.uint8)
    img[:paper] = 255
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    ox, oy = 700, paper + 180
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC) for p in _symmetric_outline_mm()], np.int32)
    cv2.polylines(img, [P], True, line, 5)
    return img


def _silhouette_scan():
    W, H = 34.0, 26.0
    width, height = 3200, 1900
    img = np.full((height, width, 3), 255, np.uint8)
    _crosses(img, (500, 500 + int(round(100 * SC))), 300, color=(0, 0, 0))
    ox, oy = 800, 700
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC)
                  for p in [(0, 0), (W, 0), (W, H), (0, H)]], np.int32)
    cv2.fillPoly(img, [P], (60, 120, 180))
    return img


CASES = {
    'slot': ('lines', _slotted_hole_tab_scan),
    'cur': ('lines', _curved_scan),
    'sym': ('lines', _symmetric_scan),
    'sil': ('silhouette', _silhouette_scan),
}


def test_regularize_helpers_are_reexported_from_the_engine():
    for name in MOVED:
        assert getattr(scan2dxf, name) is getattr(regularize, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('say', 'rep', 'LAST_MODE', 'MIN_PART_MM2', 'convert', 'main',
                 'extract_holes', 'extract_tabs', 'fit_face_pieces', 'render_overlay'):
        assert hasattr(scan2dxf, name), name


def test_is_slot_width_accepts_the_laser_slot_band():
    assert regularize.is_slot_width(4.0)
    assert regularize.is_slot_width(regularize.SLOT_W_MIN)
    assert regularize.is_slot_width(regularize.SLOT_W_MAX)
    assert not regularize.is_slot_width(2.0)
    assert not regularize.is_slot_width(6.0)


def test_simplify_contour_keeps_curve_runs_and_collapses_straight_runs():
    t = np.linspace(0.0, 10.0, 101)
    straight = np.c_[t, np.zeros_like(t)]

    out = regularize.simplify_contour(straight, np.zeros(101, bool), np.zeros(101, bool), 0.15, 0.03)

    assert len(out) <= 3

    ang = np.linspace(0.0, math.pi / 2, 101)
    arc = np.c_[np.cos(ang), np.sin(ang)]

    outc = regularize.simplify_contour(arc, np.ones(101, bool), np.zeros(101, bool), 0.15, 0.03)

    assert len(outc) > 3


def _edge(v0, v1, pts, d, c, axis=None):
    coord = None if axis is None else float(c[1] if axis == 'H' else c[0])
    return dict(t='S', v0=v0, v1=v1, pts=np.array(pts, float), len=float(np.hypot(*(np.subtract(pts[1], pts[0])))),
                fit=True, axis=axis, coord=coord, d=np.array(d, float), c=np.array(c, float))


def _slotted_face():
    """40 x 30 mm rectangle with a 4 mm wide, 10 mm deep slot from the top edge."""
    V = np.array([[0, 0], [40, 0], [40, 30], [26, 30], [26, 20], [22, 20], [22, 30], [0, 30]], float)
    items = [
        _edge(0, 1, [(0, 0), (40, 0)], [1, 0], [20, 0], 'H'),
        _edge(1, 2, [(40, 0), (40, 30)], [0, 1], [40, 15], 'V'),
        _edge(2, 3, [(40, 30), (26, 30)], [-1, 0], [33, 30], 'H'),
        _edge(3, 4, [(26, 30), (26, 20)], [0, -1], [26, 25], 'V'),
        _edge(4, 5, [(26, 20), (22, 20)], [-1, 0], [24, 20], 'H'),
        _edge(5, 6, [(22, 20), (22, 30)], [0, 1], [22, 25], 'V'),
        _edge(6, 7, [(22, 30), (0, 30)], [-1, 0], [11, 30], 'H'),
        _edge(7, 0, [(0, 30), (0, 0)], [0, -1], [0, 15], 'V'),
    ]
    return dict(id=5, V=V, C=V.copy(), items=items, sgn=1)


def test_cluster_axis_edges_averages_nearby_walls_and_finds_the_slot_width():
    face = _slotted_face()
    face['items'][0]['coord'] = 0.10
    face['items'][0]['axis'] = 'H'
    messages = []

    wslot = regularize.cluster_axis_edges([face], say=messages.append)

    assert wslot == 4.0
    assert face['slots']
    assert any(m.startswith('slot-like widths:') for m in messages)
    h_vals = sorted(c['val'] for c in face['cl']['H'])
    assert len(h_vals) == 3
    assert h_vals[0] < 0.2


def test_build_nodes_and_contour_turns_a_rectangle_into_its_four_corners():
    V = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], float)
    items = [
        _edge(0, 1, [(0, 0), (40, 0)], [1, 0], [20, 0]),
        _edge(1, 2, [(40, 0), (40, 30)], [0, 1], [40, 15]),
        _edge(2, 3, [(40, 30), (0, 30)], [-1, 0], [20, 30]),
        _edge(3, 0, [(0, 30), (0, 0)], [0, -1], [0, 15]),
    ]
    face = dict(id=2, V=V, C=V.copy(), items=items, sgn=1)

    regularize.build_nodes_and_contour([face], 0.0, say=lambda *a: None)

    poly = face['poly']
    assert poly.shape == (4, 2)
    assert np.allclose(sorted(map(tuple, poly)), sorted(map(tuple, V)), atol=1e-9)


def test_symmetrize_contour_mirrors_a_clean_half_onto_the_other():
    P = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0],
                  [40.0, 15.0], [40.0, 30.0], [30.0, 30.0], [20.0, 30.0], [10.0, 30.0],
                  [0.0, 30.0], [0.0, 15.0]])
    face = dict(id=3, poly=P.copy(), C=P.copy())
    messages = []

    regularize.symmetrize_contour([face], set(), say=messages.append)

    assert face.get('axes')
    assert any(m.startswith('face 3 symmetry:') for m in messages)
    xs = face['poly'][:, 0]
    assert abs(xs.min()) < 1e-6 and abs(xs.max() - 40.0) < 1e-6


def _check_conversion(tmp_path, prefix):
    mode, make = CASES[prefix]
    scan = tmp_path / (prefix + '.png')
    assert scan2dxf.imwrite_u(str(scan), make())
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(str(scan), str(out), name=prefix, mode=mode)

    assert dxf_path == str(out / (prefix + '.dxf'))
    assert (out / (prefix + '.dxf')).read_bytes() == (FIXTURES / (prefix + '.dxf')).read_bytes()
    assert (out / (prefix + '_report.txt')).read_bytes() == (FIXTURES / (prefix + '_report.txt')).read_bytes()
    assert '\n'.join(scan2dxf.rep) == (FIXTURES / (prefix + '_report.txt')).read_text()

    with open(out / (prefix + '.s2d'), 'rb') as got_fh, open(FIXTURES / (prefix + '.s2d'), 'rb') as exp_fh:
        got = np.load(got_fh)
        exp = np.load(exp_fh)
        assert set(got.files) == set(exp.files)
        for key in exp.files:
            assert np.array_equal(got[key], exp[key]), key


def test_slotted_hole_and_tab_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'slot')


def test_curved_notched_step_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'cur')


def test_symmetric_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'sym')


def test_silhouette_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'sil')


def _capture(dest):
    """Regenerate the golden fixtures from the current engine (pre-refactor capture)."""
    import tempfile

    dest.mkdir(parents=True, exist_ok=True)
    for prefix, (mode, make) in CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scan = tmp / (prefix + '.png')
            assert scan2dxf.imwrite_u(str(scan), make())
            out = tmp / 'out'
            scan2dxf.convert(str(scan), str(out), name=prefix, mode=mode)
            for name in (prefix + '.dxf', prefix + '.s2d', prefix + '_report.txt'):
                (dest / name).write_bytes((out / name).read_bytes())
        print('captured', prefix)


if __name__ == '__main__':
    import sys

    _capture(Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURES)
