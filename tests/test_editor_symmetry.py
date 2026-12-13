"""Симметрия контура: поиск оси и отражение половины (ядро, без tkinter)."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

import scan2dxf_fix as FX


def _damaged_house(bump=0.8):
    """Дом, симметричный относительно x=20, но с выступом bump на правой стороне."""
    return np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 15.0], [40.0 + bump, 15.0],
                     [40.0, 30.0], [20.0, 40.0], [0.0, 30.0]], float)


def _max_asymmetry(pts, origin, direction):
    """Максимальное расстояние отражённых вершин до ближайших вершин контура."""
    tree = cKDTree(np.asarray(pts, float))
    d, _ = tree.query(FX._reflect_across(pts, np.asarray(origin, float), np.asarray(direction, float)))
    return float(np.max(d))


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


def test_find_symmetry_axis_returns_the_clean_vertical_axis():
    pts = _damaged_house()

    origin, direction = FX.find_symmetry_axis(pts)

    direction = np.asarray(direction, float)
    assert abs(direction[0]) < 0.02
    assert abs(abs(direction[1]) - 1.0) < 0.02
    assert origin[0] == pytest.approx(20.0, abs=0.15)


def test_keeping_clean_half_removes_the_bump_and_is_exactly_symmetric():
    pts = _damaged_house()
    origin, direction = FX.find_symmetry_axis(pts)

    clean = FX.mirror_polygon_half(pts, (10.0, 15.0), origin, direction)

    assert _max_asymmetry(clean, origin, direction) < 1e-4
    assert clean[:, 0].max() < 40.2          # выступ справа убран
    assert clean[:, 0].min() > -0.2


def test_keeping_bumped_half_mirrors_the_bump_to_the_other_side():
    pts = _damaged_house()
    origin, direction = FX.find_symmetry_axis(pts)

    bumped = FX.mirror_polygon_half(pts, (30.0, 15.0), origin, direction)

    assert _max_asymmetry(bumped, origin, direction) < 1e-4
    assert bumped[:, 0].max() > 40.5
    assert bumped[:, 0].min() < -0.5


def test_axis_must_cross_the_contour_twice():
    pts = _damaged_house()

    with pytest.raises(FX.FixError, match='ровно в 2 точках'):
        FX.mirror_polygon_half(pts, (10.0, 15.0), (-5.0, 0.0), (0.0, 1.0))


def test_fix_symmetry_preview_leaves_state_unchanged(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])
    before = fx.ents[0]['pts'].copy()

    res = fx.fix_symmetry((10.0, 15.0), preview=True)

    assert np.array_equal(fx.ents[0]['pts'], before)
    assert fx.undo_stack == [] and fx.ops == []
    assert res['kind'] == 'symmetry'
    assert len(res['new']) < len(pts)
    assert res['new'][:, 0].max() < 40.2


def test_fix_symmetry_preview_sets_preview_axis(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])

    res = fx.fix_symmetry((10.0, 15.0), preview=True)

    assert fx.preview_axis is not None
    origin, direction = fx.preview_axis
    assert np.allclose(origin, res['axis'][0])
    assert np.allclose(direction, res['axis'][1])
    assert abs(direction[0]) < 0.02
    assert abs(abs(direction[1]) - 1.0) < 0.02
    assert np.array_equal(fx.ents[0]['pts'], pts)


def test_render_draws_dashed_axis_only_with_preview(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])
    fx.fix_symmetry((10.0, 15.0), preview=True)
    preview = dict(old=[], new=[])

    with_axis = fx.render(20.0, 15.0, 8.0, 240, 240, preview=preview, show_bg=False)
    fx.clear_preview()
    without_axis = fx.render(20.0, 15.0, 8.0, 240, 240, preview=preview, show_bg=False)

    assert np.any(np.any(with_axis != without_axis, axis=2))
    axis_px = (with_axis[:, :, 0] < 80) & (with_axis[:, :, 1] > 100) & (with_axis[:, :, 2] > 200)
    assert axis_px.sum() > 20
    rows = np.where(axis_px.any(axis=1))[0]
    assert len(rows) > 1 and np.any(np.diff(rows) > 1)          # пунктир, а не сплошная линия


def test_apply_cancel_and_undo_clear_preview_axis(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])
    fx.fix_symmetry((10.0, 15.0), preview=True)
    assert fx.preview_axis is not None

    fx.clear_preview()
    assert fx.preview_axis is None

    fx.fix_symmetry((10.0, 15.0), preview=True)
    assert fx.preview_axis is not None
    fx.fix_symmetry((10.0, 15.0))
    assert fx.preview_axis is None

    fx.preview_axis = (np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    assert fx.undo() is True
    assert fx.preview_axis is None


def test_save_after_symmetry_preview_has_no_axis_entities(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])
    fx.fix_symmetry((10.0, 15.0), preview=True)
    out = tmp_path / 'out.dxf'

    fx.save(str(out))

    text = out.read_text(encoding='utf-8', errors='ignore').upper()
    assert 'AXIS' not in text
    _prefix, ents = FX.read_dxf(str(out))
    assert [e['layer'] for e in ents] == ['CUT']
    assert len(ents) == len(fx.ents)


def test_fix_symmetry_applies_undoes_and_replays(tmp_path):
    pts = _damaged_house()
    fx = _fixer(tmp_path, [('CUT', pts)])

    text = fx.fix_symmetry((10.0, 15.0))

    assert 'Симметрия' in text
    assert len(fx.undo_stack) == 1 and len(fx.ops) == 1
    op = fx.ops[0]
    assert op['type'] == 'symmetry'
    applied = fx.ents[0]['pts'].copy()
    assert applied[:, 0].max() < 40.2

    assert fx.undo() is True
    assert np.allclose(fx.ents[0]['pts'], pts)
    assert fx.ops == []

    fresh = _fixer(tmp_path, [('CUT', pts)])
    ok, bad = fresh.replay([op])
    assert (ok, bad) == (1, 0)
    assert np.allclose(fresh.ents[0]['pts'], applied)
