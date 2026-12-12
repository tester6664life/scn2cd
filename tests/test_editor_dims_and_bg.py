"""Габариты детали под курсором, линейка и режим «без подложки»: проверяется без дисплея."""
import numpy as np
import pytest

import scan2dxf_fix as FX


def _rect(w, h, x=0.0, y=0.0, deg=0.0):
    pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    if deg:
        th = np.radians(deg)
        pts = pts @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
    return pts + np.array([x, y])


def _fixer(tmp_path, ents):
    dxf = tmp_path / 'part.dxf'
    s2d = tmp_path / 'part.s2d'
    FX.write_dxf(str(dxf), ['0', 'SECTION', '2', 'ENTITIES'],
                 [dict(layer=layer, pts=np.asarray(pts, float), closed=True) for layer, pts in ents])
    cut = [np.asarray(pts, float) for layer, pts in ents if layer == 'CUT']
    data = {'SC': 10.0, 'M': np.eye(2), 'X0': np.zeros(2), 'OFF': 0.3, 'SX': 1.0, 'SY': 1.0,
            'bg': np.zeros((4, 4), np.uint8), 'ids': np.arange(len(cut))}
    data.update({'c%d' % i: pts for i, pts in enumerate(cut)})
    with open(s2d, 'wb') as fh:
        np.savez_compressed(fh, **data)
    return FX.Fixer(str(dxf), str(s2d))


def test_min_area_dims_recovers_rotated_rectangle():
    obb_w, obb_h, tilt = FX.min_area_dims(_rect(20.0, 100.0, deg=15.0))

    assert sorted((obb_w, obb_h)) == pytest.approx([20.0, 100.0], abs=0.2)
    assert tilt == pytest.approx(15.0, abs=0.2)


def test_min_area_dims_of_axis_aligned_rectangle_has_no_tilt():
    obb_w, obb_h, tilt = FX.min_area_dims(_rect(80.0, 30.0))

    assert sorted((obb_w, obb_h)) == pytest.approx([30.0, 80.0], abs=0.1)
    assert tilt == pytest.approx(0.0, abs=0.1)


def test_inspect_at_aligned_part(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0))])

    info = fx.inspect_at((50.0, 10.0))

    assert info['part_index'] == 1 and info['part_count'] == 1
    assert (info['part_w'], info['part_h']) == pytest.approx((100.0, 20.0))
    assert sorted((info['obb_w'], info['obb_h'])) == pytest.approx([20.0, 100.0], abs=0.1)
    assert info['tilt_deg'] == pytest.approx(0.0, abs=0.1)
    assert info['hole_w'] is None and info['hole_h'] is None
    assert FX.format_part_dims(info) == 'Деталь 1/1: 100.00 × 20.00 мм'


def test_inspect_at_tilted_part_reports_part_axes(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0, deg=15.0))])
    centre = fx.ents[0]['pts'].mean(0)

    info = fx.inspect_at(centre)

    assert info['tilt_deg'] == pytest.approx(15.0, abs=0.5)
    text = FX.format_part_dims(info)
    assert text.startswith('Деталь 1/1: ')
    assert '(по осям детали: 100.00 × 20.00 мм)' in text


def test_inspect_at_reports_nested_hole(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 60.0)), ('HOLES', _rect(20.0, 10.0, x=40.0, y=25.0))])

    info = fx.inspect_at((50.0, 30.0))

    assert (info['part_w'], info['part_h']) == pytest.approx((100.0, 60.0))
    assert (info['hole_w'], info['hole_h']) == pytest.approx((20.0, 10.0))
    assert FX.format_part_dims(info).endswith('| Отверстие: 20.00 × 10.00 мм')


def test_inspect_at_outside_returns_none(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0))])

    assert fx.inspect_at((500.0, 500.0)) is None
    assert FX.format_part_dims(None) == 'Наведите на деталь для замера габаритов'


def test_inspect_at_snaps_near_the_edge(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0))])

    assert fx.inspect_at((100.8, 10.0))['part_index'] == 1
    assert fx.inspect_at((110.0, 10.0)) is None


def test_inspect_at_after_scale(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0))])

    fx.scale(1.05, 0.95)
    info = fx.inspect_at((50.0, 10.0))

    assert (info['part_w'], info['part_h']) == pytest.approx((105.0, 19.0))


def test_render_without_background_is_clean_and_keeps_frame(tmp_path):
    fx = _fixer(tmp_path, [('CUT', _rect(100.0, 20.0))])

    plain = fx.render(50.0, 10.0, 5.0, 300, 200, show_bg=False)
    scanned = fx.render(50.0, 10.0, 5.0, 300, 200, show_bg=True)

    assert plain.shape == scanned.shape == (200, 300, 3)
    assert plain[0:20, 0:20].min() >= 250
    red = (plain[:, :, 2].astype(int) - plain[:, :, 1].astype(int)) > 80
    assert red.sum() > 50
