"""Calibration, reference crosses, sheet box and edge offset live in ``s2d.crosses_and_edge``."""
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import scan2dxf
import s2d.crosses_and_edge as crosses_and_edge

DPI = 600.0
SC = DPI / 25.4
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_crosses_and_edge'

MOVED = ('load', 'refine_cross', 'find_crosses', 'find_crosses_any', 'sheet_box', 'inner_edge_offset')


def test_helpers_are_reexported_from_the_engine():
    for name in MOVED:
        assert getattr(scan2dxf, name) is getattr(crosses_and_edge, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('rep', 'LAST_MODE', 'MIN_PART_MM2', 'FILL', 'say', 'run', 'silhouette_A', 'convert', 'main'):
        assert hasattr(scan2dxf, name), name


def test_load_normalises_scanner_brightness(tmp_path):
    img = np.full((700, 900), 200, np.uint8)
    img[600:] = 100                      # darker sheet, the top strip is the reference paper
    path = tmp_path / 'dark.png'
    assert scan2dxf.imwrite_u(str(path), img)

    g = crosses_and_edge.load(str(path))

    assert g[:600].max() == 255
    assert g[650, 10] == 127             # 100 * 255 / 200
    assert g.dtype == np.uint8


def test_load_leaves_a_normal_white_scan_untouched(tmp_path):
    img = np.full((700, 900), 255, np.uint8)
    img[600:] = 90
    path = tmp_path / 'normal.png'
    assert scan2dxf.imwrite_u(str(path), img)

    assert np.array_equal(crosses_and_edge.load(str(path)), img)


def test_load_reports_a_missing_file(tmp_path):
    try:
        crosses_and_edge.load(str(tmp_path / 'missing.png'))
    except SystemExit as e:
        assert str(e).startswith('cannot read image: ')
    else:
        raise AssertionError('load() must raise SystemExit for an unreadable file')


def _cross_strip(size=(700, 3000), distance=2362):
    img = np.full(size, 255, np.uint8)
    for cx in (400, 400 + distance):
        for a in (0.0, math.pi / 2):
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            c = np.array([cx, 300.0])
            pts = np.array([c + u * 80 + v * 10, c + u * 80 - v * 10, c - u * 80 - v * 10, c - u * 80 + v * 10])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), 0)
    return img


def test_find_crosses_on_a_two_cross_strip():
    img = _cross_strip()

    a, b = crosses_and_edge.find_crosses(img)

    assert np.hypot(*(b - a)) == pytest.approx(2362.0, abs=2.0)
    assert a[0] < b[0]
    assert a[1] == pytest.approx(300.0, abs=7.0)
    assert b[1] == pytest.approx(300.0, abs=7.0)


def test_find_crosses_reports_a_missing_pair():
    img = np.full((700, 3000), 255, np.uint8)

    try:
        crosses_and_edge.find_crosses(img)
    except SystemExit as e:
        assert str(e).startswith('cross marks not found: ')
    else:
        raise AssertionError('find_crosses() must raise SystemExit without crosses')


def test_sheet_box_on_wood_grey_pixels():
    img = np.full((600, 800), 255, np.uint8)
    img[100:500, 100:700] = 215

    x0, y0, x1, y1 = crosses_and_edge.sheet_box(img)

    assert (x0, y0, x1, y1) == pytest.approx((100, 100, 700, 500), abs=16)


def _make_scan_with_crosses(path, w_mm=40.0, h_mm=30.0):
    """A 40 x 30 mm plate on wood, with two reference crosses 100 mm apart in the top strip."""
    W, H, paper = 3200, 1700, 620
    wood, line = 215, 90
    img = np.full((H, W), wood, np.uint8)
    img[:paper] = 255
    for cx in (500, 500 + int(round(100 * SC))):
        for a in (0.0, math.pi / 2):
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            c = np.array([float(cx), 300.0])
            pts = np.array([c + u * 80 + v * 10, c + u * 80 - v * 10, c - u * 80 - v * 10, c - u * 80 + v * 10])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), 0)
    x0 = (W - int(round(w_mm * SC))) // 2
    y0 = paper + 120
    x1, y1 = x0 + int(round(w_mm * SC)), y0 + int(round(h_mm * SC))
    img[y0:y1, x0:x1] = line
    img[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = wood
    assert scan2dxf.imwrite_u(str(path), img)
    return str(path)


def test_convert_matches_the_pre_refactor_golden(tmp_path):
    scan = _make_scan_with_crosses(tmp_path / 'scan.png')
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(scan, str(out), name='part', fallback_dpi=DPI)

    assert dxf_path == str(out / 'part.dxf')
    assert (out / 'part.dxf').read_bytes() == (FIXTURES / 'part.dxf').read_bytes()
    assert (out / 'part_report.txt').read_bytes() == (FIXTURES / 'part_report.txt').read_bytes()
