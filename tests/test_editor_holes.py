"""Правка внутренних окон (HOLES) по точным размерам: ядро без tkinter."""
import numpy as np
import pytest

import scan2dxf_fix as FX


def _rect(cx, cy, w, h, deg=0.0):
    base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], float)
    th = np.radians(deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return base @ rot.T + np.array([cx, cy], float)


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


def _part(tmp_path, hole_deg=0.0):
    cut = _rect(30.0, 20.0, 60.0, 40.0)
    hole = _rect(30.0, 20.0, 20.58, 4.30, hole_deg)
    return _fixer(tmp_path, [('CUT', cut), ('HOLES', hole)]), cut, hole


def test_hole_at_inside_returns_smallest_containing_hole(tmp_path):
    fx, cut, hole = _part(tmp_path)
    cut_before = [e['pts'].copy() for e in fx.ents if e['layer'] == 'CUT']
    cut_idx_before = list(fx.cut)
    face_before = dict(fx.face_of)

    info = fx.hole_at((30.0, 20.0))

    assert info is not None
    assert fx.ents[info['ent_idx']]['layer'] == 'HOLES'
    assert info['cx'] == pytest.approx(30.0, abs=1e-6)
    assert info['cy'] == pytest.approx(20.0, abs=1e-6)
    assert info['w'] == pytest.approx(20.58, abs=1e-6)
    assert info['h'] == pytest.approx(4.30, abs=1e-6)
    assert info['obb_w'] == pytest.approx(20.58, abs=0.01)
    assert info['obb_h'] == pytest.approx(4.30, abs=0.01)
    assert info['tilt_deg'] == pytest.approx(0.0, abs=0.5)
    assert np.allclose(info['pts'], hole)

    # CUT и привязка деталей не меняются
    assert fx.cut == cut_idx_before
    assert fx.face_of == face_before
    assert np.allclose([e['pts'] for e in fx.ents if e['layer'] == 'CUT'], cut_before)


def test_hole_at_finds_wall_click_within_tolerance(tmp_path):
    fx, _cut, _hole = _part(tmp_path)

    info = fx.hole_at((30.0, 20.0 + 4.30 / 2 + 1.0))

    assert info is not None
    assert info['ent_idx'] == 1


def test_hole_at_returns_none_outside_all_holes(tmp_path):
    fx, _cut, _hole = _part(tmp_path)

    assert fx.hole_at((5.0, 5.0)) is None


def test_fix_hole_resizes_axis_aligned_hole_and_shifts_centre(tmp_path):
    fx, cut, _hole = _part(tmp_path)
    cut_before = fx.ents[0]['pts'].copy()

    text = fx.fix_hole((30.0, 20.0), 20.0, 3.5, dx=0.5, dy=-0.25)

    assert text == 'Окно обновлено: 20.00 × 3.50 мм'
    P = fx.ents[1]['pts']
    lo, hi = P.min(0), P.max(0)
    assert hi[0] - lo[0] == pytest.approx(20.0, abs=1e-9)
    assert hi[1] - lo[1] == pytest.approx(3.5, abs=1e-9)
    assert (lo + hi) / 2 == pytest.approx((30.5, 19.75), abs=1e-9)
    assert fx.ents[1]['closed'] is True and len(P) == 4
    assert np.allclose(fx.ents[0]['pts'], cut_before)
    assert fx.ops[-1] == dict(type='hole', pt=[30.0, 20.0], w=20.0, h=3.5, dx=0.5, dy=-0.25)


def test_fix_hole_keeps_orientation_of_tilted_hole(tmp_path):
    fx, cut, _hole = _part(tmp_path, hole_deg=15.0)
    cut_before = fx.ents[0]['pts'].copy()

    fx.fix_hole((30.0, 20.0), 20.0, 3.5)

    P = fx.ents[1]['pts']
    obb_w, obb_h, tilt = FX.min_area_dims(P)
    assert obb_w == pytest.approx(20.0, abs=0.5)
    assert obb_h == pytest.approx(3.5, abs=0.5)
    assert tilt == pytest.approx(15.0, abs=1.0)
    assert FX._polygon_centroid(P) == pytest.approx((30.0, 20.0), abs=0.1)
    assert np.allclose(fx.ents[0]['pts'], cut_before)


@pytest.mark.parametrize('kwargs', [dict(width=0.0, height=3.5), dict(width=20.0, height=0.1),
                                    dict(width=float('nan'), height=3.5), dict(width=20.0, height=float('inf'))])
def test_fix_hole_rejects_invalid_sizes(tmp_path, kwargs):
    fx, _cut, hole = _part(tmp_path)

    with pytest.raises(FX.FixError):
        fx.fix_hole((30.0, 20.0), **kwargs)

    assert np.allclose(fx.ents[1]['pts'], hole)
    assert fx.undo_stack == [] and fx.ops == []


def test_fix_hole_requires_a_hole_at_the_click(tmp_path):
    fx, _cut, _hole = _part(tmp_path)

    with pytest.raises(FX.FixError, match='HOLES'):
        fx.fix_hole((5.0, 5.0), 20.0, 3.5)


def test_fix_hole_undo_restores_vertices_and_replay_repeats_edit(tmp_path):
    fx, _cut, hole = _part(tmp_path)

    fx.fix_hole((30.0, 20.0), 20.0, 3.5, dx=0.5, dy=-0.25)
    applied = fx.ents[1]['pts'].copy()
    op = fx.ops[-1]
    assert len(fx.undo_stack) == 1

    assert fx.undo() is True
    assert np.allclose(fx.ents[1]['pts'], hole)
    assert fx.ops == []

    fresh = _fixer(tmp_path, [('CUT', _rect(30.0, 20.0, 60.0, 40.0)), ('HOLES', hole)])
    ok, bad = fresh.replay([op])
    assert (ok, bad) == (1, 0)
    assert np.allclose(fresh.ents[1]['pts'], applied)
