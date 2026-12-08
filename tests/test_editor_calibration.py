"""Калибровка X/Y по двум кликам в редакторе: чистый расчёт и совместимость open_editor (без дисплея)."""
import inspect
import os
import subprocess
import sys

import pytest

import scan2dxf_app
from scan2dxf_fix import FixError


def test_calibrate_from_segments_no_rotation_uses_absolute_spans():
    fx, fy, sx, sy = scan2dxf_app.calibrate_from_segments(
        (110.0, 5.0), (10.0, 5.0), 101.0, (0.0, 70.0), (0.0, 20.0), 49.5)

    assert (fx, fy) == pytest.approx((1.01, 0.99))
    assert (sx, sy) == pytest.approx((1.01, 0.99))


def test_calibrate_from_segments_rotation_90_swaps_scanner_profile():
    fx, fy, sx, sy = scan2dxf_app.calibrate_from_segments(
        (0.0, 0.0), (100.0, 0.0), 101.0, (0.0, 0.0), (0.0, 50.0), 49.5, rot_deg=90)

    assert (fx, fy) == pytest.approx((1.01, 0.99))
    assert (sx, sy) == pytest.approx((0.99, 1.01))


def test_calibrate_from_segments_updates_cumulative_scale():
    fx, fy, sx, sy = scan2dxf_app.calibrate_from_segments(
        (0.0, 0.0), (100.0, 0.0), 100.5, (0.0, 0.0), (0.0, 100.0), 99.5,
        cur_sx=1.01, cur_sy=0.99)

    assert (fx, fy) == pytest.approx((1.005, 0.995))
    assert sx == pytest.approx(1.01 * 1.005)
    assert sy == pytest.approx(0.99 * 0.995)


@pytest.mark.parametrize('p1x, p2x, p1y, p2y, axis', [
    ((0.0, 0.0), (0.9, 0.0), (0.0, 0.0), (0.0, 50.0), 'X'),
    ((0.0, 0.0), (100.0, 0.0), (0.0, 0.0), (0.0, 0.9), 'Y'),
])
def test_calibrate_from_segments_rejects_too_small_span(p1x, p2x, p1y, p2y, axis):
    with pytest.raises(FixError, match='слишком близко'):
        scan2dxf_app.calibrate_from_segments(p1x, p2x, 100.0, p1y, p2y, 100.0)


def test_calibrate_from_segments_rejects_extreme_scale_ratio():
    with pytest.raises(FixError, match='вне допустимого диапазона'):
        scan2dxf_app.calibrate_from_segments(
            (0.0, 0.0), (100.0, 0.0), 1000.0, (0.0, 0.0), (0.0, 100.0), 100.0)


def test_open_editor_signature_keeps_backward_compatibility():
    sig = inspect.signature(scan2dxf_app.open_editor)

    assert list(sig.parameters) == ['master', 'result', 'on_calibration_saved']
    assert sig.parameters['on_calibration_saved'].default is None
    sig.bind(object(), {'name': 'деталь'})


def test_app_imports_without_tkinter():
    env = dict(os.environ)
    env.pop('DISPLAY', None)
    code = 'import sys, scan2dxf_app; print("tkinter" in sys.modules)'

    out = subprocess.run([sys.executable, '-c', code], cwd=scan2dxf_app.APP_DIR, env=env,
                         capture_output=True, text=True)

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'
