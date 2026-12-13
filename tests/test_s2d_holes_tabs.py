"""Holes, tabs and per-face verification live in ``s2d.holes_tabs``.

The extraction must keep the engine's public surface and its pixel output byte-identical,
so both synthetic conversions are pinned against fixtures captured from the pre-refactor
``main`` branch.
"""
import math
import re
from pathlib import Path

import cv2
import numpy as np

import scan2dxf
import s2d.holes_tabs as holes_tabs

DPI = 600.0
SC = DPI / 25.4
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_holes_tabs'

MOVED = ('extract_holes', 'extract_tabs', 'verify_faces', 'HOLE_Q')


def _crosses(img, xs, y, arm=80, half=10, color=0):
    for cx in xs:
        for angle in (0.0, math.pi / 2):
            u = np.array([math.cos(angle), math.sin(angle)])
            v = np.array([-u[1], u[0]])
            c = np.array([float(cx), float(y)])
            pts = np.array([c + u * arm + v * half, c + u * arm - v * half,
                            c - u * arm - v * half, c - u * arm + v * half])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), color)


def _lines_scan_with_hole_and_tab(w_mm=40.0, h_mm=30.0, tab_mm=1.2, hole_w=12.0, hole_h=8.0):
    """A 40 x 30 mm burnt outline with a tab gap and a bright interior window with a shadow band."""
    width, height, paper = 3200, 2200, 620
    wood, line, hole, shadow = 215, 90, 245, 120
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
    hw = int(round(hole_w * SC))
    hh = int(round(hole_h * SC))
    hx0 = (x0 + x1) // 2 - hw // 2
    hy0 = (y0 + y1) // 2 - hh // 2
    hx1, hy1 = hx0 + hw, hy0 + hh
    img[hy0:hy1, hx0:hx1] = hole
    cv2.rectangle(img, (hx0, hy0), (hx1, hy1), line, 4)
    band = int(round(0.9 * SC))
    img[hy1 - 4 - band:hy1 - 4, hx0 + 4:hx1 - 4] = shadow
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


def test_holes_tabs_helpers_are_reexported_from_the_engine():
    for name in MOVED:
        assert getattr(scan2dxf, name) is getattr(holes_tabs, name), name


def test_extract_holes_finds_a_smooth_interior_window():
    rng = np.random.default_rng(0)
    wood = 215 + rng.normal(0, 6, (200, 200))
    g = np.clip(wood, 0, 255).astype(np.uint8)
    g[70:130, 60:140] = 245
    faces = [{'id': 7}]
    pxc = {7: np.array([[50, 50], [150, 50], [150, 140], [50, 140]], float)}

    holes = holes_tabs.extract_holes(g, 10.0, faces, pxc, lambda P: np.asarray(P, float), say=lambda *a: None)

    assert len(holes) == 1
    hole = holes[0]
    assert hole.shape == (4, 2)
    assert 50 <= hole[:, 0].max() - hole[:, 0].min() <= 80
    assert 30 <= hole[:, 1].max() - hole[:, 1].min() <= 60


def test_extract_tabs_finds_an_unlit_stretch():
    g = np.full((200, 200), 215, np.uint8)
    cv2.rectangle(g, (40, 40), (160, 160), 80, 4)
    g[158:163, 86:114] = 215              # 2.8 mm gap in the bottom edge
    faces = [{'id': 3, 'poly': np.array([[4, 4], [16, 4], [16, 16], [4, 16]], float)}]
    to_px = lambda P: np.atleast_2d(P) * 10.0   # noqa: E731
    to_mm = lambda P: np.atleast_2d(P) / 10.0   # noqa: E731
    messages = []

    tabs, longgaps = holes_tabs.extract_tabs(g, faces, {'gaps': [], 'mode': 'lines'}, to_mm, to_px, say=messages.append)

    assert any(0.8 <= t[3] <= 1.2 for t in tabs)
    assert messages[0].startswith('tabs (uncut bridges 0.35-2.6 mm):')
    assert messages[1].startswith('longer unlit stretches (>2.6 mm, for review):')


def test_extract_tabs_attaches_stage_a_gaps():
    g = np.full((200, 200), 215, np.uint8)
    faces = [{'id': 3, 'poly': np.array([[4, 4], [16, 4], [16, 16], [4, 16]], float)}]
    to_px = lambda P: np.atleast_2d(P) * 10.0   # noqa: E731
    to_mm = lambda P: np.atleast_2d(P) / 10.0   # noqa: E731
    A = {'gaps': [dict(p0=(40, 40), p1=(41, 40), mm=1.0)], 'mode': 'lines'}

    tabs, _ = holes_tabs.extract_tabs(g, faces, A, to_mm, to_px, say=lambda *a: None)

    assert len(tabs) == 1
    assert tabs[0][0] == 3
    assert tabs[0][3] == 1.0
    assert np.allclose(tabs[0][4], [4.05, 4.0])


def test_extract_tabs_is_empty_in_silhouette_mode():
    g = np.full((200, 200), 215, np.uint8)
    faces = [{'id': 3, 'poly': np.array([[4, 4], [16, 4], [16, 16], [4, 16]], float)}]
    to_px = lambda P: np.atleast_2d(P) * 10.0   # noqa: E731
    to_mm = lambda P: np.atleast_2d(P) / 10.0   # noqa: E731
    A = {'gaps': [dict(p0=(40, 40), p1=(41, 40), mm=1.0)], 'mode': 'silhouette'}
    messages = []

    tabs, longgaps = holes_tabs.extract_tabs(g, faces, A, to_mm, to_px, say=messages.append)

    assert (tabs, longgaps) == ([], [])
    assert messages[0].startswith('tabs (uncut bridges 0.35-2.6 mm): 0')
    assert messages[1].startswith('longer unlit stretches (>2.6 mm, for review): 0')


def test_verify_faces_reports_perimeter_and_skeleton_deviation():
    sk = np.zeros((200, 200), bool)
    sk[40, 40:161] = True
    sk[160, 40:161] = True
    sk[40:161, 40] = True
    sk[40:161, 160] = True
    faces = [{'id': 5, 'poly': np.array([[40, 40], [160, 40], [160, 160], [40, 160]], float)}]
    messages = []

    holes_tabs.verify_faces(faces, {'bridged': sk}, lambda P: np.asarray(P, float),
                            lambda P: np.asarray(P, float), 1.0, 0, say=messages.append)

    assert len(messages) == 1
    assert re.fullmatch(
        r'face 5: perimeter 480 mm, deviation from scan line: '
        r'median \d+\.\d{2}, 95% \d+\.\d{2}, max \d+\.\d{2} mm',
        messages[0],
    )


def _check_conversion(tmp_path, scan_image, mode, prefix):
    scan = tmp_path / (prefix + '.png')
    assert scan2dxf.imwrite_u(str(scan), scan_image)
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(str(scan), str(out), name=prefix, mode=mode)

    assert dxf_path == str(out / (prefix + '.dxf'))
    assert (out / (prefix + '.dxf')).read_bytes() == (FIXTURES / (prefix + '.dxf')).read_bytes()
    report = (FIXTURES / (prefix + '_report.txt')).read_text()
    assert (out / (prefix + '_report.txt')).read_bytes() == (FIXTURES / (prefix + '_report.txt')).read_bytes()
    assert '\n'.join(scan2dxf.rep) == report

    with open(out / (prefix + '.s2d'), 'rb') as got_fh, open(FIXTURES / (prefix + '.s2d'), 'rb') as exp_fh:
        got = np.load(got_fh)
        exp = np.load(exp_fh)
        assert set(got.files) == set(exp.files)
        for key in exp.files:
            assert np.array_equal(got[key], exp[key]), key


def test_lines_with_hole_and_tab_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, _lines_scan_with_hole_and_tab(), 'lines', 'lh')


def test_silhouette_conversion_is_byte_identical_to_the_pre_refactor_engine(tmp_path):
    _check_conversion(tmp_path, _silhouette_scan(), 'silhouette', 'sil')
