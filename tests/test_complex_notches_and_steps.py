"""Notch junctions, apex preservation, jog axis snapping and crisp steps."""
import numpy as np
import pytest

import scan2dxf as s2d


def test_smooth_join_keeps_a_sharp_apex_as_a_node():
    left = np.array([[0.0, -1.0], [1.0, 0.0]])
    right = np.array([[1.0, 0.0], [0.2, 1.0]])

    assert not s2d.smooth_join(left, right)


def test_smooth_join_accepts_a_gentle_curve_continuation():
    left = np.array([[0.0, 0.0], [1.0, 0.0]])
    right = np.array([[1.0, 0.0], [2.0, 0.1]])

    assert s2d.smooth_join(left, right)


def test_line_circle_returns_both_intersections():
    line = dict(c=np.array([0.0, -5.0]), d=np.array([0.0, 1.0]))

    p, q = s2d.line_circle(line, np.zeros(2), 2.0)

    assert sorted([p[1], q[1]]) == pytest.approx([-2.0, 2.0])
    assert p[0] == pytest.approx(0.0) and q[0] == pytest.approx(0.0)


def test_line_circle_returns_none_when_the_line_misses():
    line = dict(c=np.array([5.0, 0.0]), d=np.array([0.0, 1.0]))

    assert s2d.line_circle(line, np.zeros(2), 2.0) is None


def _arc(deg0, deg1, n=50):
    ang = np.radians(np.linspace(deg0, deg1, n))
    return np.c_[2.0 * np.cos(ang), 2.0 * np.sin(ang)]


def test_trim_arc_drops_a_laser_nub_past_the_rim():
    item = dict(cxy=_arc(0.0, 130.0))
    rim = np.array([2.0 * np.cos(np.radians(120.0)), 2.0 * np.sin(np.radians(120.0))])

    s2d.trim_arc(item, rim, True)

    assert len(item['cxy']) < 50
    assert item['cxy'][-1] == pytest.approx(rim)


def test_trim_arc_cuts_the_start_back_to_the_rim():
    item = dict(cxy=_arc(-20.0, 120.0))
    rim = np.array([2.0 * np.cos(np.radians(10.0)), 2.0 * np.sin(np.radians(10.0))])

    s2d.trim_arc(item, rim, False)

    assert len(item['cxy']) < 50
    assert item['cxy'][0] == pytest.approx(rim)


def test_step_clean_turns_a_diagonal_connector_into_a_crisp_step():
    # two vertical walls at x=10 and x=9.5 joined by a 1.58 mm diagonal: the step must become horizontal
    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, -5.0], [9.5, -6.5], [9.5, -20.0], [0.0, -20.0]])

    out, nfix = s2d.step_clean(poly)

    assert nfix == 1
    step = out[2:4]
    assert abs(step[0][1] - step[1][1]) < 0.05
    assert abs(abs(step[0][0] - step[1][0]) - 0.5) < 0.05


def test_step_clean_leaves_a_long_chamfer_alone():
    # a 45 deg chamfer between two perpendicular walls is a real feature, not a step
    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, -5.0], [6.0, -9.0], [0.0, -9.0]])

    out, nfix = s2d.step_clean(poly)

    assert nfix == 0
    assert np.allclose(out, poly)
