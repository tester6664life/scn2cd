"""Independent X/Y scaling of the contour, scanner-scale helper and UTF-8 DXF paths."""
import numpy as np
import pytest

import scan2dxf
from scan2dxf_fix import Fixer, FixError, compute_scanner_scales, read_dxf, write_dxf

SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])


def _make_fixer(tmp_path, name='деталь-тест', off=0.3, sx=1.0, sy=1.0):
    dxf = tmp_path / (name + '.dxf')
    s2d = tmp_path / (name + '.s2d')
    prefix = ['0', 'SECTION', '2', 'ENTITIES']
    write_dxf(str(dxf), prefix, [dict(layer='CUT', pts=SQUARE.copy(), closed=True)])
    with open(s2d, 'wb') as fh:  # np.savez would append .npz to a plain path
        np.savez_compressed(
            fh, SC=10.0, M=np.eye(2), X0=np.zeros(2), OFF=off, SX=sx, SY=sy,
            bg=np.zeros((4, 4), np.uint8), ids=np.array([0]), c0=SQUARE.copy(),
        )
    return Fixer(str(dxf), str(s2d)), dxf, s2d


def test_compute_scanner_scales_no_rotation():
    sx, sy = compute_scanner_scales(100.0, 101.0, 50.0, 49.5)
    assert sx == pytest.approx(1.01)
    assert sy == pytest.approx(0.99)


def test_compute_scanner_scales_rotation_90_swaps_axes():
    assert compute_scanner_scales(100.0, 101.0, 50.0, 49.5, rot_deg=90) == pytest.approx((0.99, 1.01))
    assert compute_scanner_scales(100.0, 101.0, 50.0, 49.5, rot_deg=270) == pytest.approx((0.99, 1.01))
    assert compute_scanner_scales(100.0, 101.0, 50.0, 49.5, rot_deg=180) == pytest.approx((1.01, 0.99))


def test_compute_scanner_scales_cumulative():
    sx, sy = compute_scanner_scales(100.0, 100.5, 100.0, 99.5, cur_sx=1.01, cur_sy=0.99)
    assert sx == pytest.approx(1.01 * 1.005)
    assert sy == pytest.approx(0.99 * 0.995)


@pytest.mark.parametrize('args', [
    (0.0, 100.0, 100.0, 100.0),
    (100.0, 0.0, 100.0, 100.0),
    (100.0, 100.0, -1.0, 100.0),
    (100.0, 100.0, 100.0, float('nan')),
    (float('inf'), 100.0, 100.0, 100.0),
])
def test_compute_scanner_scales_rejects_bad_numbers(args):
    with pytest.raises(FixError):
        compute_scanner_scales(*args)


@pytest.mark.parametrize('real_x, real_y', [(250.0, 100.0), (40.0, 100.0), (100.0, 250.0)])
def test_compute_scanner_scales_rejects_extreme_factors(real_x, real_y):
    with pytest.raises(FixError):
        compute_scanner_scales(100.0, real_x, 100.0, real_y)


def test_scale_two_factors_undo_and_undo_state(tmp_path):
    fx, _, s2d = _make_fixer(tmp_path)
    before = [e['pts'].copy() for e in fx.ents]
    before_c = fx.contours[0].copy()

    fx.scale(1.02, 0.98)

    assert np.allclose(fx.ents[0]['pts'], before * np.array([1.02, 0.98]))
    assert np.allclose(fx.contours[0], before_c * np.array([1.02, 0.98]))
    assert fx.SX == pytest.approx(1.02)
    assert fx.SY == pytest.approx(0.98)
    assert fx.OFF == pytest.approx(0.3 * 0.5 * (1.02 + 0.98))
    assert fx.ops == [dict(type='scale', fx=1.02, fy=0.98)]

    assert fx.undo() is True
    assert np.allclose(fx.ents[0]['pts'], before)
    assert np.allclose(fx.contours[0], before_c)
    assert fx.SX == pytest.approx(1.0)
    assert fx.SY == pytest.approx(1.0)
    assert fx.OFF == pytest.approx(0.3)
    assert fx.ops == []
    assert fx.undo() is False


def test_scale_single_factor_keeps_legacy_behaviour(tmp_path):
    fx, _, _ = _make_fixer(tmp_path)
    fx.scale(1.05)
    assert fx.SX == pytest.approx(1.05)
    assert fx.SY == pytest.approx(1.05)
    assert fx.ops == [dict(type='scale', fx=1.05, fy=1.05)]


def test_scale_rejects_out_of_range(tmp_path):
    fx, _, _ = _make_fixer(tmp_path)
    with pytest.raises(FixError):
        fx.scale(1.5)
    with pytest.raises(FixError):
        fx.scale(1.0, 0.5)
    assert fx.ops == []


@pytest.mark.parametrize('op, exp_sx, exp_sy', [
    (dict(type='scale', f=1.02), 1.02, 1.02),
    (dict(type='scale', f=[1.02, 0.98]), 1.02, 0.98),
    (dict(type='scale', fx=1.02, fy=0.98), 1.02, 0.98),
])
def test_replay_accepts_legacy_and_two_factor_ops(tmp_path, op, exp_sx, exp_sy):
    fx, _, _ = _make_fixer(tmp_path)
    ok, bad = fx.replay([op])
    assert (ok, bad) == (1, 0)
    assert fx.SX == pytest.approx(exp_sx)
    assert fx.SY == pytest.approx(exp_sy)
    assert np.allclose(fx.ents[0]['pts'], SQUARE * np.array([exp_sx, exp_sy]))


def test_save_writes_dxf_only_and_replay_does_not_double_apply(tmp_path):
    fx, _, s2d = _make_fixer(tmp_path)
    fx.scale(1.02, 0.98)
    out = tmp_path / 'правка.dxf'
    fx.save(str(out))

    _, ents = read_dxf(str(out))
    assert np.allclose(ents[0]['pts'], SQUARE * np.array([1.02, 0.98]))

    fresh = Fixer(str(out), str(s2d))
    assert fresh.SX == pytest.approx(1.0)
    assert fresh.SY == pytest.approx(1.0)
    ok, bad = fresh.replay([dict(type='scale', fx=1.02, fy=0.98)])
    assert (ok, bad) == (1, 0)
    assert fresh.SX == pytest.approx(1.02)
    assert fresh.SY == pytest.approx(0.98)


def test_write_read_dxf_utf8_cyrillic_path(tmp_path):
    path = tmp_path / 'деталь-контур.dxf'
    prefix = ['0', 'SECTION', '2', 'ENTITIES']
    write_dxf(str(path), prefix, [dict(layer='КОНТУР', pts=SQUARE, closed=True)])

    raw = path.read_bytes()
    assert 'КОНТУР'.encode('utf-8') in raw
    raw.decode('utf-8')
    pre, ents = read_dxf(str(path))
    assert pre == prefix
    assert len(ents) == 1
    assert ents[0]['layer'] == 'КОНТУР'
    assert np.allclose(ents[0]['pts'], SQUARE)
    assert ents[0]['closed'] is True


@pytest.mark.parametrize('kwargs', [dict(sx=0), dict(sy=0), dict(sx=-1.0), dict(sx=float('nan'))])
def test_convert_rejects_non_positive_scale(tmp_path, kwargs):
    with pytest.raises(ValueError):
        scan2dxf.convert(str(tmp_path / 'нет.png'), str(tmp_path), **kwargs)
