"""Frame measurement and per-face edge fitting live in ``s2d.edges``.

The extraction must keep the engine's public surface and its output byte-identical, so
three synthetic 600 dpi conversions (a curved part with a semicircular notch and an
angled step, a slotted/tabbed part, and a silhouette scan) are pinned against fixtures
captured from the pre-refactor ``main`` branch.
"""
import math
from pathlib import Path

import cv2
import numpy as np

import scan2dxf

DPI = 600.0
SC = DPI / 25.4
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_edges'

MOVED = (
    'is_stop_ledge',
    'extract_pixel_contours',
    'measure_frame',
    'fit_edge',
    'fit_face_pieces',
    'unstair',
    'tooth_split',
    'axis_rescue',
    'kasa_circle',
    'find_ledge',
    'tan_ok',
    'make_curve',
    'EPS',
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


def _slotted_outline_mm():
    """52 x 30 mm plate with a 4 mm slot cut down from the top edge."""
    W, H = 52.0, 30.0
    return np.array([(0, 0), (W, 0), (W, H), (30, H), (30, H - 12), (26, H - 12), (26, H), (0, H)], float)


def _slotted_scan():
    H = 30.0
    width, height, paper = 3400, 2100, 620
    wood, line = 215, 90
    img = np.full((height, width), wood, np.uint8)
    img[:paper] = 255
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    ox, oy = 700, paper + 180
    P = np.array([(ox + p[0] * SC, oy + (H - p[1]) * SC) for p in _slotted_outline_mm()], np.int32)
    cv2.polylines(img, [P], True, line, 5)
    gx, gy = int(ox + 40 * SC), int(oy + H * SC)
    img[gy - 4:gy + 4, gx - 14:gx + 14] = wood          # 1.2 mm tab gap in the bottom edge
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
    'cur': ('lines', _curved_scan),
    'slot': ('lines', _slotted_scan),
    'sil': ('silhouette', _silhouette_scan),
}


def test_edges_helpers_are_reexported_from_the_engine():
    import s2d.edges as edges

    for name in MOVED:
        assert getattr(scan2dxf, name) is getattr(edges, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('say', 'rep', 'LAST_MODE', 'MIN_PART_MM2', 'CLTOL', 'EPS', 'STEP',
                 'simplify_contour', 'is_slot_width', 'convert', 'main'):
        assert hasattr(scan2dxf, name), name


def test_fit_edge_snaps_a_clean_horizontal_run():
    import s2d.edges as edges

    t = np.linspace(0.0, 10.0, 60)
    pts = np.c_[t, 0.05 * np.sin(t)]

    r = edges.fit_edge(pts, 1, np.array([1.0, 0.0]), 10.0, 0.0)

    assert r is not None
    assert r['axis'] == 'H'
    assert abs(r['coord']) < 0.05
    assert np.array_equal(r['d'], np.array([1.0, 0.0]))


def test_fit_edge_rejects_a_short_piece():
    import s2d.edges as edges

    pts = np.array([[0.0, 0.0], [0.3, 0.0]], float)

    assert edges.fit_edge(pts, 1, np.array([1.0, 0.0]), 0.3, 0.0) is None


def test_kasa_circle_recovers_the_notch_radius():
    import s2d.edges as edges

    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    P = np.c_[1.0 + 2.0 * np.cos(ang), 3.0 + 2.0 * np.sin(ang)]

    c, r = edges.kasa_circle(P)

    assert np.allclose(c, [1.0, 3.0], atol=1e-9)
    assert abs(r - 2.0) < 1e-9


def test_measure_frame_reports_weighted_axis_angles():
    import s2d.edges as edges

    pxc = {2: np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)}
    messages = []

    ah, av = edges.measure_frame(pxc, 0.0, 1.0, say=messages.append)

    assert abs(ah) < 1e-9 and abs(av) < 1e-9
    assert messages[0].startswith('axis angles: H 0.000 deg (2 segs), V 0.000 deg (2 segs)')


def test_extract_pixel_contours_traces_each_face():
    import s2d.edges as edges

    lab = np.zeros((60, 60), np.int32)
    lab[10:40, 15:45] = 7

    pxc = edges.extract_pixel_contours(lab, [{'id': 7}], 5)

    assert list(pxc) == [7]
    assert pxc[7].shape[1] == 2
    assert pxc[7][:, 1].min() >= 15.0 and pxc[7][:, 1].max() <= 45.0


def test_unstair_traces_a_fake_staircase_as_one_slanted_run():
    import s2d.edges as edges

    u = np.array([math.cos(math.radians(10)), math.sin(math.radians(10))])
    items = []
    for k in range(4):
        p0 = u * (4.0 * k)
        p1 = u * (4.0 * (k + 1))
        items.append(dict(t='S', v0=k, v1=k + 1, pts=np.array([p0, p1]), len=4.0, fit=False, axis=None))

    out, nun, newV = edges.unstair(items, len(items), 1, 0.0)

    assert nun == 1
    assert len(out) == 1
    assert out[0]['t'] in ('S', 'C')


def test_tooth_split_keeps_a_sharp_tooth_on_a_curve():
    import s2d.edges as edges

    ang = np.linspace(0.0, math.radians(60), 90)
    R = 20.0
    pts = np.c_[R * np.cos(ang), R * np.sin(ang)]
    mid = len(pts) // 2
    pts[mid] += np.array([0.0, 1.2])                 # sharp radial tooth
    item = dict(t='C', v0=0, v1=1, pts=pts, len=0.0, fit=False, axis=None)

    out, ntk, newV = edges.tooth_split([item], 2, say=lambda *a: None)

    assert ntk >= 1
    assert any(x.get('raw') for x in out)


def test_axis_rescue_forces_a_near_vertical_stub_between_horizontal_walls():
    import s2d.edges as edges

    def wall(v0, v1):
        return dict(t='S', fit=True, axis='H', coord=0.0, len=20.0, v0=v0, v1=v1,
                    pts=np.array([[0.0, 0.0], [20.0, 0.0]]), c=np.array([0.0, 0.0]), d=np.array([1.0, 0.0]))

    stub = dict(t='C', fit=False, axis=None, v0=1, v1=2,
                pts=np.c_[10.0 + 0.02 * np.arange(6), np.linspace(0.0, 4.0, 6)], len=0.0)
    items = [wall(0, 1), stub, wall(2, 3)]
    kept = set()

    nres = edges.axis_rescue(items, 1, 0.0, 9, kept, say=lambda *a: None)

    assert nres == 1
    assert items[1]['axis'] == 'V'


def test_find_ledge_spots_a_half_millimetre_step():
    import s2d.edges as edges

    xs = np.linspace(0.0, 20.0, 401)
    P = np.c_[xs, np.where(xs < 10.0, 0.0, 0.5)]

    ledge = edges.find_ledge(P)

    assert ledge is not None
    assert abs(abs(ledge[3] - ledge[2]) - 0.5) < 0.05


def test_tan_ok_accepts_tangent_and_rejects_a_corner():
    import s2d.edges as edges

    xs = np.linspace(0.0, 10.0, 21)
    straight = np.c_[xs, np.zeros_like(xs)]
    corner = np.c_[np.zeros_like(xs), xs]

    assert edges.tan_ok({'pts': straight}, {'pts': straight})
    assert not edges.tan_ok({'pts': straight}, {'pts': corner})


def test_make_curve_smooths_and_applies_the_outward_offset():
    import s2d.edges as edges

    ang = np.linspace(0.0, math.radians(80), 120)
    P = np.c_[20.0 * np.cos(ang), 20.0 * np.sin(ang)]
    B = {'pts': P}

    base = edges.make_curve(B, 1, 0.0)
    shifted = edges.make_curve(B, 1, 0.5)

    assert base.shape[0] > 2
    assert np.allclose(base[0], P[0], atol=0.2)
    assert 0.3 < np.hypot(*(shifted[0] - P[0])) < 0.7
    assert np.hypot(*(shifted[len(shifted) // 2] - base[len(base) // 2])) > 0.3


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


def test_curved_notched_step_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'cur')


def test_slotted_tabbed_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, 'slot')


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
