"""Stage A (calibration, line mask, skeleton, gap bridging, faces) lives in ``s2d.stage_a``.

The extraction must keep the engine's public surface and its pixel output byte-identical,
so both synthetic conversions are pinned against fixtures captured from the pre-refactor
``main`` branch.
"""
import math
from pathlib import Path

import cv2
import numpy as np

import scan2dxf
import s2d.stage_a as stage_a

DPI = 600.0
SC = DPI / 25.4
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_stage_a'

MOVED = (
    'endpoints',
    'tips',
    'auto_thresholds',
    'line_mask',
    'clean_components',
    'run',
    'silhouette_A',
    'FILL',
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


def _lines_scan(w_mm=40.0, h_mm=30.0, tab_mm=1.2):
    """A 40 x 30 mm burnt outline on wood, with two crosses and a tab gap in the bottom edge."""
    width, height, paper = 3200, 1700, 620
    wood, line = 215, 90
    img = np.full((height, width), wood, np.uint8)
    img[:paper] = 255
    _crosses(img, (500, 500 + int(round(100 * SC))), 300)
    x0 = (width - int(round(w_mm * SC))) // 2
    y0 = paper + 120
    x1 = x0 + int(round(w_mm * SC))
    y1 = y0 + int(round(h_mm * SC))
    img[y0:y1, x0:x1] = line
    img[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = wood
    gap = int(round(tab_mm * SC))
    gx = (x0 + x1) // 2
    img[y1 - 4:y1, gx - gap // 2:gx + gap // 2] = wood
    return img


def _silhouette_scan(w_mm=30.0, h_mm=24.0):
    """A coloured part on a white background, with two black crosses in the top strip."""
    width, height = 3200, 1800
    img = np.full((height, width, 3), 255, np.uint8)
    _crosses(img, (500, 500 + int(round(100 * SC))), 300, color=(0, 0, 0))
    x0 = (width - int(round(w_mm * SC))) // 2
    y0 = 900
    x1 = x0 + int(round(w_mm * SC))
    y1 = y0 + int(round(h_mm * SC))
    img[y0:y1, x0:x1] = (60, 120, 180)
    return img


def test_stage_a_helpers_are_reexported_from_the_engine():
    for name in MOVED:
        assert getattr(scan2dxf, name) is getattr(stage_a, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('rep', 'LAST_MODE', 'MIN_PART_MM2', 'say', 'convert', 'main'):
        assert hasattr(scan2dxf, name), name


def test_auto_thresholds_keeps_the_validated_defaults_for_ordinary_scans():
    d = np.full((200, 200), 36.0, np.float32)
    d[100:110, 100:120] = 183.0
    messages = []

    lo, hi = stage_a.auto_thresholds(d, (0, 0, 200, 200), say=messages.append)

    assert (lo, hi) == (45, 85)
    assert messages == ['line thresholds (auto): lo 45 hi 85  [line contrast 183, texture 36]']


def test_auto_thresholds_follows_the_scan_contrast():
    d = np.full((200, 200), 10.0, np.float32)
    d[100:110, 100:120] = 100.0

    lo, hi = stage_a.auto_thresholds(d, (0, 0, 200, 200), say=lambda *a: None)

    assert (lo, hi) == (23, 46)


def test_line_mask_closes_a_tab_gap_and_records_it_in_the_local_fill_list():
    g = np.full((300, 320), 220, np.uint8)
    cv2.rectangle(g, (60, 60), (260, 240), 80, 4)
    g[238:242, 150:175] = 220           # 1.25 mm tab gap in the bottom edge
    fills = []

    mask = stage_a.line_mask(g, (0, 0, 320, 300), 20.0, T_LO=45, T_HI=85,
                             fills=fills, say=lambda *a: None)

    assert mask.dtype == bool
    assert mask.shape == g.shape
    assert int(mask.sum()) > 0
    assert len(fills) == 1
    (p0, p1, mm) = fills[0]
    assert p0[0] < p1[0] and abs(p0[1] - p1[1]) <= 1
    assert mm == 1.25
    assert stage_a.FILL == fills        # the module list stays compatible with the old behaviour


def test_endpoints_and_tips_find_the_two_ends_of_a_skeleton_line():
    skeleton = np.zeros((40, 60), bool)
    skeleton[20, 10:50] = True

    assert np.array_equal(np.argwhere(stage_a.endpoints(skeleton)), [[20, 10], [20, 49]])
    assert np.array_equal(stage_a.tips(skeleton), [[20, 10], [20, 49]])


def _check_conversion(tmp_path, scan_image, mode, prefix, golden_prefix):
    scan = tmp_path / (prefix + '.png')
    assert scan2dxf.imwrite_u(str(scan), scan_image)
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(str(scan), str(out), name=prefix, mode=mode)

    assert dxf_path == str(out / (prefix + '.dxf'))
    assert (out / (prefix + '.dxf')).read_bytes() == (FIXTURES / (golden_prefix + '.dxf')).read_bytes()
    report = (FIXTURES / (golden_prefix + '_report.txt')).read_text()
    assert (out / (prefix + '_report.txt')).read_bytes() == (FIXTURES / (golden_prefix + '_report.txt')).read_bytes()
    assert '\n'.join(scan2dxf.rep) == report
    assert not any(line.startswith(('crosses', 'skeleton px', 'faces')) for line in scan2dxf.rep)
    assert scan2dxf.LAST_MODE == mode


def test_lines_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, _lines_scan(), 'lines', 'lines', 'lines')


def test_silhouette_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, _silhouette_scan(), 'silhouette', 'sil', 'sil')
