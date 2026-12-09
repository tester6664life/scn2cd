"""Regression tests for the accuracy fixes: slot width band, stop-ledge gate, hole edge, half blending."""
import numpy as np
import pytest

import scan2dxf as s2d


def test_slot_width_band_accepts_measured_laser_slots():
    # set 7 measures 4.44-4.50 mm, sets 8/9 measure 4.24-4.34 mm
    assert s2d.is_slot_width(4.48)
    assert s2d.is_slot_width(4.29)
    assert s2d.is_slot_width(s2d.SLOT_W_MIN)
    assert s2d.is_slot_width(s2d.SLOT_W_MAX)


def test_slot_width_band_rejects_non_slots():
    assert not s2d.is_slot_width(3.1)
    assert not s2d.is_slot_width(5.0)


def test_stop_ledge_rejects_residual_tracing_offset():
    # 0.20-0.26 mm steps are the residual bias the symmetry blend is meant to remove, not real ledges
    assert not s2d.is_stop_ledge(0.23, 0.5)
    assert not s2d.is_stop_ledge(-0.26, 0.5)
    assert s2d.is_stop_ledge(0.45, 0.5)
    assert s2d.is_stop_ledge(-0.64, 1.0)


def test_stop_ledge_rejects_long_or_large_steps():
    assert not s2d.is_stop_ledge(0.45, 3.0)      # too long to be a ledge
    assert not s2d.is_stop_ledge(1.2, 0.5)       # too deep, this is a stair


def test_band_edge_places_caliper_inside_the_shadow_band():
    o = np.arange(-10, 20)
    win = (o >= -5) & (o <= 15)
    pf = np.full(o.shape, 220.0)
    pf[(o >= 2) & (o <= 10)] = 50.0
    # dark band spans o=2..10; a 0.7 fraction puts the cut edge at 2 + 0.7*8 = 7.6 -> 8
    assert s2d.band_edge(o, win, pf, Iin=80.0, m_=50.0, band_f=0.7) == 8
    assert s2d.band_edge(o, win, pf, Iin=80.0, m_=50.0, band_f=0.5) == 6


def test_band_edge_falls_back_when_no_band_is_found():
    o = np.arange(-10, 20)
    win = (o >= -5) & (o <= 15)
    pf = np.full(o.shape, 220.0)
    assert s2d.band_edge(o, win, pf, Iin=220.0, m_=220.0) == 6


def test_blend_half_pts_averages_a_one_sided_offset():
    # kept half sits at +2.2 mm, the mirrored partner at +2.0 mm: blending must return +2.1 mm
    x = np.linspace(0.0, 10.0, 101)
    pts = np.c_[x, np.full(x.shape, 2.2)]
    mirror_pts = np.c_[x, np.full(x.shape, 2.0)]
    out, residual = s2d.blend_half_pts(pts, mirror_pts, mirror_pts)
    assert np.allclose(out[1:-1, 1], 2.1)
    assert residual == pytest.approx(0.2, abs=1e-9)


def test_blend_half_pts_leaves_unpaired_points_alone():
    x = np.linspace(0.0, 10.0, 101)
    pts = np.c_[x, np.full(x.shape, 5.0)]
    mirror_pts = np.c_[x, np.full(x.shape, 2.0)]
    out, residual = s2d.blend_half_pts(pts, mirror_pts, mirror_pts)
    assert np.allclose(out, pts)
    assert residual == 0.0
