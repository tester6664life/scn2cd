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
    'run_gui': ['initial_files', 'start_mainloop'],
}


def _live_tk_available():
    if not os.environ.get('DISPLAY'):
        return False
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    return True


live_tk = pytest.mark.skipif(not _live_tk_available(), reason='tkinter or DISPLAY unavailable')


def _walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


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


def test_run_gui_uses_two_tabs_and_calibration_helper():
    source = inspect.getsource(scan2dxf_app.run_gui)

    assert 'ttk.Notebook' in source
    for title in ('Работа', 'Настройки', '1. Сканы', '2. Режим распознавания', '3. Куда сохранить', '4. Запуск',
                  'Калибровка сканера (X/Y)', 'Масштаб по умолчанию', 'Справка', 'Преобразовать в DXF'):
        assert title in source, title
    assert 'format_calibration_status' in source
    assert "state='readonly'" in source


def test_editor_has_single_calibration_action_and_dynamic_hint():
    source = inspect.getsource(scan2dxf_app.open_editor)

    assert 'Калибровка X/Y' in source
    assert 'Линейка (1 размер)…' not in source
    assert 'wraplength=max(320' in source


def test_app_compiles_cleanly(tmp_path):
    py_compile.compile(scan2dxf_app.__file__, cfile=str(tmp_path / 'scan2dxf_app.pyc'), doraise=True)


@live_tk
def test_run_gui_builds_two_tabs_live(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import ttk

    monkeypatch.setattr(scan2dxf_app, 'SETTINGS_FILE', str(tmp_path / 'settings.json'))
    try:
        root = scan2dxf_app.run_gui(start_mainloop=False)
    except tk.TclError as exc:
        pytest.skip('Tk unavailable: %s' % exc)
    try:
        root.update_idletasks()
        root.update()
        notebooks = [w for w in _walk(root) if isinstance(w, ttk.Notebook)]
        assert notebooks, 'no ttk.Notebook found'
        nb = notebooks[0]
        assert [nb.tab(i, 'text') for i in range(nb.index('end'))] == ['Работа', 'Настройки']
    finally:
        root.destroy()


@live_tk
def test_open_editor_hint_fits_window_live(tmp_path):
    import numpy as np
    import tkinter as tk

    import scan2dxf_fix

    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    dxf = tmp_path / 'part.dxf'
    s2d = tmp_path / 'part.s2d'
    scan2dxf_fix.write_dxf(str(dxf), ['0', 'SECTION', '2', 'ENTITIES'],
                           [dict(layer='CUT', pts=square.copy(), closed=True)])
    with open(s2d, 'wb') as fh:
        np.savez_compressed(fh, SC=10.0, M=np.eye(2), X0=np.zeros(2), OFF=0.3, SX=1.0, SY=1.0,
                            bg=np.zeros((4, 4), np.uint8), ids=np.array([0]), c0=square.copy())
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip('Tk unavailable: %s' % exc)
    win = None
    try:
        editor = scan2dxf_app.open_editor(root, dict(name='part', dxf=str(dxf), s2d=str(s2d), rot_deg=0))
        win, hint = editor['win'], editor['hint']
        win.update_idletasks()
        win.update()
        assert win.winfo_width() > 1
        assert hint.winfo_width() <= win.winfo_width()
        assert hint.winfo_rootx() + hint.winfo_width() <= win.winfo_rootx() + win.winfo_width()
    finally:
        if win is not None:
            win.destroy()
        root.destroy()
