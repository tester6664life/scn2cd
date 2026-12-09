"""Чистые помощники и каркас интерфейса: проверяются без дисплея и без tkinter."""
import inspect
import os
import py_compile
import subprocess
import sys

import pytest

import scan2dxf_app

PUBLIC_SIGNATURES = {
    'load_settings': [],
    'save_settings': ['d'],
    'parse_mm': ['text'],
    'resolve_scan_axes': ['scanner_sx', 'scanner_sy', 'rot_deg'],
    'resolve_fallback_dpi': ['allow_fallback', 'fallback_mode', 'img_dpi', 'rescaled_to_600'],
    'calibrate_from_segments': ['p1x', 'p2x', 'real_x', 'p1y', 'p2y', 'real_y', 'cur_sx', 'cur_sy', 'rot_deg'],
    'check_scan': ['path', 'ruler_mm', 'skip_dpi', 'allow_dpi_fallback'],
    'prep_scan': ['path', 'ruler_mm', 'tmpdir'],
    'process_one': ['path', 'ruler_mm', 'outdir', 'mode', 'name', 'scanner_sx', 'scanner_sy',
                    'fallback_dpi', 'allow_dpi_fallback', 'fallback_dpi_mode'],
    '_process_one': ['path', 'ruler_mm', 'outdir', 'mode', 'name', 'tmpdir', 'scanner_sx', 'scanner_sy',
                     'fallback_dpi', 'allow_dpi_fallback', 'fallback_dpi_mode'],
    'analyse_report': ['report'],
    'traffic_light': ['info', 'mode_used', 'kind'],
    'open_editor': ['master', 'result', 'on_calibration_saved'],
    'run_gui': ['initial_files'],
}


def test_calibration_status_for_default_scales():
    text, calibrated = scan2dxf_app.format_calibration_status(1.0, 1.0)

    assert calibrated is False
    assert text == 'Не откалиброван (X=1.0000  Y=1.0000) — можно пропустить'


def test_calibration_status_for_calibrated_scales():
    text, calibrated = scan2dxf_app.format_calibration_status(1.002, 0.996)

    assert calibrated is True
    assert text == 'Откалиброван: X=1.0020  Y=0.9960'


@pytest.mark.parametrize('sx, sy', [(1.00005, 1.0), (1.0, 0.99995)])
def test_calibration_status_ignores_tiny_deviations(sx, sy):
    _text, calibrated = scan2dxf_app.format_calibration_status(sx, sy)

    assert calibrated is False


def test_public_functions_keep_their_signatures():
    for name, params in PUBLIC_SIGNATURES.items():
        sig = inspect.signature(getattr(scan2dxf_app, name))
        assert list(sig.parameters) == params, name


def test_module_imports_without_tkinter():
    env = dict(os.environ)
    env.pop('DISPLAY', None)
    code = 'import sys, scan2dxf_app; print("tkinter" in sys.modules)'

    out = subprocess.run([sys.executable, '-c', code], cwd=scan2dxf_app.APP_DIR, env=env,
                         capture_output=True, text=True)

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'


def test_gui_functions_import_tkinter_lazily():
    for name in ('run_gui', 'open_editor'):
        source = inspect.getsource(getattr(scan2dxf_app, name))
        assert 'import tkinter as tk' in source, name


def test_run_gui_shows_four_cards_and_uses_calibration_helper():
    source = inspect.getsource(scan2dxf_app.run_gui)

    for title in ('1. Сканы', '2. Калибровка сканера (X/Y)', '3. Масштаб листа и режим', '4. Вывод и запуск'):
        assert title in source, title
    assert 'format_calibration_status' in source


def test_editor_measure_button_has_distinct_label():
    source = inspect.getsource(scan2dxf_app.open_editor)

    assert 'Линейка (1 размер)…' in source
    assert 'Проверить размер…' not in source


def test_app_compiles_cleanly(tmp_path):
    py_compile.compile(scan2dxf_app.__file__, cfile=str(tmp_path / 'scan2dxf_app.pyc'), doraise=True)
