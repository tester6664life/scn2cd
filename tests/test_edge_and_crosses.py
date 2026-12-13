"""Headless tests for the burnt-line inner edge and tilted reference crosses."""
import math

import cv2
import numpy as np
import pytest

import scan2dxf as s2d

SC = 20.0  # px/mm, keeps the synthetic geometry exact and fast


def _groove_scan(gradient_lo=120, gradient_hi=250, groove_fraction=0.13):
    """Bright sheet with a 1.1 mm wide burnt groove around a 15 x 15 mm rectangle.

    The brightness ramps across the sheet, so the measurement has to follow the local
    wood brightness instead of relying on one global white level.
    """
    h = w = 700
    yy, xx = np.mgrid[0:h, 0:w]
    base = (gradient_lo + (gradient_hi - gradient_lo) * xx / (w - 1) + 15.0 * yy / (h - 1)).clip(0, 255).astype(np.float32)
    groove = np.zeros((h, w), np.uint8)
    cv2.rectangle(groove, (189, 189), (511, 511), 255, -1)   # 1.1 mm band centred on x/y = 200 and 500
    cv2.rectangle(groove, (211, 211), (489, 489), 0, -1)
    img = base.copy()
    img[groove > 0] = base[groove > 0] * groove_fraction
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def test_inner_edge_offset_reads_wide_groove_under_uneven_lighting():
    img = _groove_scan()
    pxc = {1: np.array([[200, 200], [500, 200], [500, 500], [200, 500]], float)}

    x = s2d.inner_edge_offset(img, pxc, SC, None, None)

    assert x is not None
    assert x < 0                      # the part side of the skeleton, never an outward flip
    assert abs(x) > 0.45              # wider than the old cap, so the widened cap is what makes this readable
    assert x == pytest.approx(-0.55, abs=0.06)


def test_inner_edge_offset_is_stable_when_the_sheet_is_darker():
    img = _groove_scan(gradient_lo=95, gradient_hi=205, groove_fraction=0.15)
    pxc = {1: np.array([[200, 200], [500, 200], [500, 500], [200, 500]], float)}

    x = s2d.inner_edge_offset(img, pxc, SC, None, None)

    assert x == pytest.approx(-0.55, abs=0.07)


def _cross_scan(angle_deg, distance=2362.0, size=3000):
    """Two dark plus-shaped reference marks, both rotated by angle_deg."""
    img = np.full((size, size), 255, np.uint8)
    ang = math.radians(angle_deg)
    p = np.array([400.0, 400.0])
    q = p + distance * np.array([math.cos(ang), math.sin(ang)])
    for c in (p, q):
        for a in (ang, ang + math.pi / 2):
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            pts = np.array([c + u * 80 + v * 10, c + u * 80 - v * 10,
                            c - u * 80 - v * 10, c - u * 80 + v * 10])
            cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), 0)
    return img, p, q


def test_find_crosses_any_accepts_eight_degree_tilt():
    img, p, q = _cross_scan(8.0)
    assert abs(q[1] - p[1]) > 200    # the old horizontal-alignment gate rejected this pair

    a, b = s2d.find_crosses_any(img)

    assert np.hypot(*(b - a)) == pytest.approx(2362.0, abs=5.0)
    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    assert angle == pytest.approx(8.0, abs=1.0)


def test_find_crosses_any_accepts_fifteen_degree_tilt():
    img, _, _ = _cross_scan(15.0)

    a, b = s2d.find_crosses_any(img)

    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    assert angle == pytest.approx(15.0, abs=1.0)


def test_find_crosses_any_rejects_pairs_beyond_fifteen_degrees():
    img, _, _ = _cross_scan(20.0)

    with pytest.raises(SystemExit):
        s2d.find_crosses_any(img)
