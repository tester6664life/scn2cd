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
    'format_calibration_result': ['sx', 'sy', 'fx', 'fy', 'in_editor'],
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


def test_compute_window_box_full_hd_keeps_preferred_size():
    w, h, x, y, min_w, min_h = scan2dxf_app.compute_window_box(1040, 700, 1920, 1080, preferred_w=1120, preferred_h=800)

    assert (w, h) == (1120, 800)
    assert (x, y) == ((1920 - 1120) // 2, (1080 - 800) // 2)
    assert (min_w, min_h) == (1040, 700)


def test_compute_window_box_compact_screen_clamps_height_and_keeps_window_inside():
    w, h, x, y, min_w, min_h = scan2dxf_app.compute_window_box(1040, 700, 1280, 720, preferred_h=800)

    assert h == 720 - 88
    assert y >= 0
    assert y + h <= 720
    assert w <= 1280 - 40
    assert (min_w, min_h) == (1040, h)


def test_compute_window_box_large_content_wins_over_preferred_width():
    w, h, x, y, min_w, min_h = scan2dxf_app.compute_window_box(1600, 700, 1920, 1080, preferred_w=1040)

    assert w == 1600
    assert x == (1920 - 1600) // 2
    assert min_w == 1600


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


def _info(p95, mx, **extra):
    return dict(faces=[dict(p95=p95, mx=mx)], contours=1, holes=0, gaps=0, **extra)


def test_traffic_light_wording_distinguishes_all_levels():
    green, green_head, _ = scan2dxf_app.traffic_light(_info(0.1, 0.2), 'lines', 'grey')
    assert green == scan2dxf_app.GREEN
    assert 'осью выжженной линии' in green_head
    assert 'ширину прожога' in green_head

    yellow, _, yellow_details = scan2dxf_app.traffic_light(_info(0.8, 3.0), 'lines', 'grey')
    assert yellow == scan2dxf_app.YELLOW
    assert any('смещён от оси линии' in d for d in yellow_details)

    red, red_head, red_details = scan2dxf_app.traffic_light(_info(0.1, 0.2, invalid_metrics=True), 'lines', 'grey')
    assert red == scan2dxf_app.RED
    assert 'отклонен' in (red_head + ' ' + ' '.join(red_details)).lower()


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


def test_editor_has_background_toggle_and_ruler_mode_in_source():
    source = inspect.getsource(scan2dxf_app.open_editor)

    assert 'Подложка  (B)' in source
    assert 'Линейка (замер)' in source
    assert 'show_bg=show_bg.get()' in source
    assert 'format_part_dims' in source
    assert 'inspect_at' in source


@live_tk
def test_open_editor_background_toggle_and_ruler_mode_live(tmp_path):
    import types

    import numpy as np
    import tkinter as tk
    from tkinter import ttk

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
        win = editor['win']
        win.update_idletasks()
        win.update()

        checks = [w for w in _walk(win) if isinstance(w, ttk.Checkbutton) and 'Подложка' in str(w.cget('text'))]
        assert checks, 'no background toggle'
        assert editor['show_bg'].get() is True
        checks[0].invoke()
        win.update()
        assert editor['show_bg'].get() is False
        editor['handlers']['toggle_bg']()
        win.update()
        assert editor['show_bg'].get() is True

        editor['handlers']['key'](types.SimpleNamespace(char='b', keysym='b', keycode=66, widget=win))
        assert editor['show_bg'].get() is False
        entry = tk.Entry(win)
        editor['handlers']['key'](types.SimpleNamespace(char='b', keysym='b', keycode=66, widget=entry))
        assert editor['show_bg'].get() is False
        entry.destroy()
        editor['handlers']['key'](types.SimpleNamespace(char='b', keysym='b', keycode=66, widget=win))
        assert editor['show_bg'].get() is True

        combos = [w for w in _walk(win) if isinstance(w, ttk.Combobox)]
        ruler = [w for w in combos if 'Линейка (замер)' in tuple(w.cget('values'))]
        assert ruler, 'ruler mode missing from the mode selector'
        editor['mode_var'].set('Линейка (замер)')
        ruler[0].event_generate('<<ComboboxSelected>>')
        win.update()

        editor['handlers']['fit']()
        win.update()
        editor['handlers']['ruler_click'](np.array([0.0, 0.0]))
        editor['handlers']['ruler_click'](np.array([3.0, 4.0]))
        win.update()
        assert editor['st']['ruler_line'] is not None

        editor['handlers']['update_dims'](types.SimpleNamespace(x=editor['st']['w'] // 2, y=editor['st']['h'] // 2))
        assert editor['dims_var'].get().startswith('Деталь 1/1')
        assert editor['dims_label'].winfo_width() >= 0
    finally:
        if win is not None:
            win.destroy()
        root.destroy()


def _widget_text(widget):
    try:
        return str(widget.cget('text'))
    except Exception:
        return None


def _assert_inside(win, widget):
    assert widget.winfo_ismapped(), widget
    x = widget.winfo_rootx() - win.winfo_rootx()
    y = widget.winfo_rooty() - win.winfo_rooty()
    assert x >= 0 and y >= 0, (widget, x, y)
    assert x + widget.winfo_width() <= win.winfo_width(), (widget, x, widget.winfo_width(), win.winfo_width())
    assert y + widget.winfo_height() <= win.winfo_height(), (widget, y, widget.winfo_height(), win.winfo_height())


def _assert_texts_inside(win, texts):
    widgets = list(_walk(win))
    for text in texts:
        matches = [w for w in widgets if _widget_text(w) == text and w.winfo_ismapped()]
        assert matches, 'not visible: %s' % text
        _assert_inside(win, matches[0])


@live_tk
def test_run_gui_action_buttons_fit_inside_window_on_both_tabs(tmp_path, monkeypatch):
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
        nb = [w for w in _walk(root) if isinstance(w, ttk.Notebook)][0]

        nb.select(0)
        root.update_idletasks()
        root.update()
        _assert_texts_inside(root, ['Преобразовать в DXF', 'Добавить…', 'Папка…', 'Очистить', 'Выбрать…',
                                    'Редактор контура и масштаба…', 'Открыть DXF', 'Открыть папку'])

        nb.select(1)
        root.update_idletasks()
        root.update()
        _assert_texts_inside(root, ['Калибровка X/Y…', 'Сброс', '? Подсказка',
                                    'Редактор контура и масштаба…', 'Открыть DXF', 'Открыть папку'])
    finally:
        root.destroy()


@live_tk
def test_open_editor_toolbar_and_status_fit_inside_window(tmp_path):
    import numpy as np
    import tkinter as tk

    import scan2dxf_fix

    square = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [0.0, 40.0]])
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
        win = editor['win']
        win.update_idletasks()
        win.update()

        _assert_texts_inside(win, ['Применить  (Enter)', 'Отмена  (Esc)', 'Отменить правку  (Z)',
                                   'Следующий участок  (N)', 'Калибровка X/Y', 'Сохранить  (Ctrl+S)',
                                   'Показать всё  (F)', 'Подложка  (B)'])
        _assert_inside(win, editor['dims_label'])

        status_hints = [w for w in _walk(win) if str(_widget_text(w) or '').startswith('Колесо: масштаб')]
        assert status_hints, 'status hint missing'
        _assert_inside(win, status_hints[0])
    finally:
        if win is not None:
            win.destroy()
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


@live_tk
def test_open_editor_hover_updates_dims_at_real_canvas_coordinates(tmp_path):
    import tkinter as tk

    import numpy as np

    import scan2dxf_fix

    rect = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]])
    dxf = tmp_path / 'part.dxf'
    s2d = tmp_path / 'part.s2d'
    scan2dxf_fix.write_dxf(str(dxf), ['0', 'SECTION', '2', 'ENTITIES'],
                           [dict(layer='CUT', pts=rect.copy(), closed=True)])
    with open(s2d, 'wb') as fh:
        np.savez_compressed(fh, SC=10.0, M=np.eye(2), X0=np.zeros(2), OFF=0.3, SX=1.0, SY=1.0,
                            bg=np.zeros((4, 4), np.uint8), ids=np.array([0]), c0=rect.copy())
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip('Tk unavailable: %s' % exc)
    win = None
    try:
        editor = scan2dxf_app.open_editor(root, dict(name='part', dxf=str(dxf), s2d=str(s2d), rot_deg=0))
        win = editor['win']
        win.update_idletasks()
        win.update()
        editor['handlers']['fit']()
        win.update()

        canvas = [w for w in _walk(win) if isinstance(w, tk.Canvas)][0]
        st = editor['st']
        assert (st['w'], st['h']) == (canvas.winfo_width(), canvas.winfo_height())
        assert editor['dims_var'].get() == 'Наведите на деталь для замера габаритов'

        def pixel(x_mm, y_mm):
            """пиксель холста, в который render() рисует точку (x_mm, y_mm)"""
            return (int(round((x_mm - st['cx']) * st['z'] + st['w'] / 2)),
                    int(round((st['cy'] - y_mm) * st['z'] + st['h'] / 2)))

        centre = pixel(20.0, 15.0)
        assert 0 < centre[0] < st['w'] and 0 < centre[1] < st['h']
        canvas.event_generate('<Motion>', x=centre[0], y=centre[1])
        win.update()
        assert editor['dims_var'].get() == 'Деталь 1/1: 40.00 × 30.00 мм'

        margin = pixel(20.0 - (st['w'] / 2 - 2) / st['z'], 15.0 + (st['h'] / 2 - 2) / st['z'])
        assert (margin[0], margin[1]) == (2, 2)
        canvas.event_generate('<Motion>', x=margin[0], y=margin[1])
        win.update()
        assert editor['dims_var'].get() == 'Наведите на деталь для замера габаритов'

        canvas.event_generate('<ButtonPress-1>', x=centre[0], y=centre[1])
        canvas.event_generate('<ButtonRelease-1>', x=centre[0], y=centre[1])
        win.update()
        assert editor['dims_var'].get() == 'Деталь 1/1: 40.00 × 30.00 мм'
    finally:
        if win is not None:
            win.destroy()
        root.destroy()


@live_tk
def test_open_editor_has_hole_size_mode_live(tmp_path):
    import numpy as np
    import tkinter as tk
    from tkinter import ttk

    import scan2dxf_fix

    cut = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [0.0, 40.0]])
    hole = np.array([[25.0, 18.0], [35.0, 18.0], [35.0, 22.0], [25.0, 22.0]])
    dxf = tmp_path / 'holes.dxf'
    s2d = tmp_path / 'holes.s2d'
    scan2dxf_fix.write_dxf(str(dxf), ['0', 'SECTION', '2', 'ENTITIES'],
                           [dict(layer='CUT', pts=cut, closed=True), dict(layer='HOLES', pts=hole, closed=True)])
    with open(s2d, 'wb') as fh:
        np.savez_compressed(fh, SC=10.0, M=np.eye(2), X0=np.zeros(2), OFF=0.3, SX=1.0, SY=1.0,
                            bg=np.zeros((4, 4), np.uint8), ids=np.array([0]), c0=cut)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip('Tk unavailable: %s' % exc)
    win = None
    try:
        editor = scan2dxf_app.open_editor(root, dict(name='holes', dxf=str(dxf), s2d=str(s2d), rot_deg=0))
        win = editor['win']
        win.update_idletasks()
        win.update()

        combos = [w for w in _walk(win) if isinstance(w, ttk.Combobox)]
        assert any('Окно / паз (размер)' in tuple(w.cget('values')) for w in combos)
        assert editor['fx'].hole_at((30.0, 20.0)) is not None
    finally:
        if win is not None:
            win.destroy()
        root.destroy()


@live_tk
def test_open_editor_dims_label_fits_and_has_symmetry_mode_live(tmp_path):
    import types

    import numpy as np
    import tkinter as tk
    from tkinter import ttk

    import scan2dxf_fix

    base = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [0.0, 40.0]])
    th = np.radians(15.0)
    rect = base @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
    dxf = tmp_path / 'tilted.dxf'
    s2d = tmp_path / 'tilted.s2d'
    scan2dxf_fix.write_dxf(str(dxf), ['0', 'SECTION', '2', 'ENTITIES'],
                           [dict(layer='CUT', pts=rect.copy(), closed=True)])
    with open(s2d, 'wb') as fh:
        np.savez_compressed(fh, SC=10.0, M=np.eye(2), X0=np.zeros(2), OFF=0.3, SX=1.0, SY=1.0,
                            bg=np.zeros((4, 4), np.uint8), ids=np.array([0]), c0=rect.copy())
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip('Tk unavailable: %s' % exc)
    win = None
    try:
        editor = scan2dxf_app.open_editor(root, dict(name='tilted', dxf=str(dxf), s2d=str(s2d), rot_deg=0))
        win = editor['win']
        win.update_idletasks()
        win.update()
        editor['handlers']['fit']()
        win.update()

        st = editor['st']
        centre = rect.mean(0)
        px = int(round((centre[0] - st['cx']) * st['z'] + st['w'] / 2))
        py = int(round((st['cy'] - centre[1]) * st['z'] + st['h'] / 2))
        editor['handlers']['update_dims'](types.SimpleNamespace(x=px, y=py))
        win.update_idletasks()
        win.update()

        text = editor['dims_var'].get()
        assert '(по осям детали:' in text
        label = editor['dims_label']
        assert label.winfo_x() + label.winfo_reqwidth() <= win.winfo_width()

        combos = [w for w in _walk(win) if isinstance(w, ttk.Combobox)]
        assert any('Симметрия (половина)' in tuple(w.cget('values')) for w in combos)
    finally:
        if win is not None:
            win.destroy()
        root.destroy()
