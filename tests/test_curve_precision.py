"""Curve fidelity: smooth runs keep tight chords while straight runs stay sparse."""
import numpy as np
from scipy.spatial import cKDTree

import scan2dxf

STEP_600DPI = 25.4 / 600.0


def _sample_circle(radius, step=STEP_600DPI, cx=0.0, cy=0.0):
    n = max(int(round(2 * np.pi * radius / step)), 16)
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + radius * np.cos(a), cy + radius * np.sin(a)]


def _densify(P, step=0.02):
    Q = np.r_[P, P[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    t = np.arange(0, s[-1], step)
    return np.c_[np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])]


def _max_deviation(P, out):
    """Largest distance from the source polyline to the simplified closed contour."""
    dense = _densify(np.asarray(out, float))
    return float(cKDTree(dense).query(np.asarray(P, float))[0].max())


def test_smooth_circle_keeps_tight_chords():
    radius = 25.0
    P = _sample_circle(radius)
    kc = np.ones(len(P), bool)
    kp = np.zeros(len(P), bool)

    out = scan2dxf.simplify_contour(P, kc, kp, 0.15, 0.03)

    assert _max_deviation(P, out) <= 0.06
    Q = np.r_[out, out[:1]]
    chords = np.hypot(*np.diff(Q, axis=0).T)
    assert chords.max() <= 3.0, 'curve was flattened into coarse chords: %.2f mm' % chords.max()
    assert len(out) >= 60


def test_straight_edges_stay_minimal():
    w, h = 40.0, 30.0
    rng = np.random.default_rng(7)

    def edge(a, b):
        n = max(int(round(np.hypot(*(b - a)) / STEP_600DPI)), 2)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        pts = a + (b - a) * t
        d = (b - a) / np.hypot(*(b - a))
        nrm = np.array([-d[1], d[0]])
        return pts + nrm * rng.uniform(-0.05, 0.05, (len(pts), 1))

    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    P = np.vstack([edge(corners[i], corners[(i + 1) % 4]) for i in range(4)])
    kc = np.zeros(len(P), bool)
    kp = np.zeros(len(P), bool)

    out = scan2dxf.simplify_contour(P, kc, kp, 0.15, 0.03)

    assert len(out) <= 8, 'straight rectangle should stay at ~4 vertices, got %d' % len(out)
    assert _max_deviation(P, out) <= 0.15


def test_mixed_contour_curve_dense_straight_sparse():
    r = 10.0
    half = 20.0
    right = _sample_circle(r, cx=half, cy=0.0)
    right = right[(right[:, 0] >= half) | (np.abs(right[:, 1]) < 1e-9)]
    right = right[np.argsort(np.arctan2(right[:, 1], right[:, 0] - half))]
    top = np.c_[np.linspace(half, -half, int(round(2 * half / STEP_600DPI)), endpoint=False), np.full(int(round(2 * half / STEP_600DPI)), r)]
    left = _sample_circle(r, cx=-half, cy=0.0)
    left = left[left[:, 0] <= -half]
    left = left[np.argsort(np.arctan2(left[:, 1], left[:, 0] + half))]
    bottom = np.c_[np.linspace(-half, half, int(round(2 * half / STEP_600DPI)), endpoint=False), np.full(int(round(2 * half / STEP_600DPI)), -r)]
    P = np.vstack([right, top, left, bottom])
    kc = np.r_[np.ones(len(right), bool), np.zeros(len(top), bool), np.ones(len(left), bool), np.zeros(len(bottom), bool)]
    kp = np.zeros(len(P), bool)

    out = scan2dxf.simplify_contour(P, kc, kp, 0.15, 0.03)

    assert _max_deviation(P, out) <= 0.06
    on_straight = (np.abs(np.abs(out[:, 1]) - r) < 0.05) & (np.abs(out[:, 0]) <= half + 0.05)
    assert on_straight.sum() <= 8, 'straight sides kept too many vertices: %d' % on_straight.sum()
    on_arc = (np.abs(out[:, 0]) >= half - 0.05) | (np.abs(out[:, 0] + half) <= 0.05)
    assert on_arc.sum() >= 30, 'curved ends too sparse: %d' % on_arc.sum()
