"""Калибровка сканера по осям: хранение настроек, поворот скана и передача поправок в convert()."""
import json
import os
import subprocess
import sys

import pytest

import scan2dxf
import scan2dxf_app


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(scan2dxf_app, 'SETTINGS_FILE', str(path))
    return path


def test_settings_roundtrip_keeps_scanner_scales(settings_file):
    scan2dxf_app.save_settings({'scanner_sx': 1.02, 'scanner_sy': 0.98, 'ruler_mm': '99.5'})

    st = scan2dxf_app.load_settings()
    assert st['scanner_sx'] == pytest.approx(1.02)
    assert st['scanner_sy'] == pytest.approx(0.98)
    assert st['ruler_mm'] == '99.5'


def test_settings_defaults_have_unit_scanner_scales(settings_file):
    st = scan2dxf_app.load_settings()
    assert st['scanner_sx'] == 1.0
    assert st['scanner_sy'] == 1.0


@pytest.mark.parametrize('raw, exp', [
    ({'scanner_sx': 'abc', 'scanner_sy': None}, (1.0, 1.0)),
    ({'scanner_sx': float('nan'), 'scanner_sy': float('inf')}, (1.0, 1.0)),
    ({'scanner_sx': 0.1, 'scanner_sy': 9.0}, (0.5, 2.0)),
    ({'scanner_sx': 1.25, 'scanner_sy': 0.8}, (1.25, 0.8)),
])
def test_load_settings_validates_scanner_scales(settings_file, raw, exp):
    settings_file.write_text(json.dumps(raw), encoding='utf-8')

    st = scan2dxf_app.load_settings()
    assert (st['scanner_sx'], st['scanner_sy']) == pytest.approx(exp)


def test_load_settings_survives_corrupt_file(settings_file):
    settings_file.write_text('{не json', encoding='utf-8')

    st = scan2dxf_app.load_settings()
    assert st['scanner_sx'] == 1.0
    assert st['scanner_sy'] == 1.0


@pytest.mark.parametrize('rot, exp', [
    (0, (1.02, 0.98)),
    (90, (0.98, 1.02)),
    (180, (1.02, 0.98)),
    (270, (0.98, 1.02)),
    (-90, (0.98, 1.02)),
    (450, (0.98, 1.02)),
])
def test_resolve_scan_axes(rot, exp):
    assert scan2dxf_app.resolve_scan_axes(1.02, 0.98, rot) == pytest.approx(exp)


@pytest.mark.parametrize('text, exp', [
    ('148,9', 148.9),
    ('148.9', 148.9),
    (' 99,5 мм', 99.5),
    ('100', 100.0),
    ('-5', -5.0),
    ('1 000', None),
    ('', None),
    ('abc', None),
    ('nan', None),
    ('inf', None),
])
def test_parse_mm_accepts_decimal_comma(text, exp):
    assert scan2dxf_app.parse_mm(text) == exp


@pytest.fixture
def fake_convert(monkeypatch):
    calls = []

    def convert(path, outdir, name=None, ruler_mm=100.0, **kwargs):
        calls.append(dict(path=path, outdir=outdir, name=name, ruler=ruler_mm, **kwargs))
        return os.path.join(outdir, (name or 'scan') + '.dxf')

    monkeypatch.setattr(scan2dxf, 'convert', convert)
    monkeypatch.setattr(scan2dxf_app, 'check_scan', lambda *a, **k: [])
    return calls


@pytest.mark.parametrize('rot, exp', [
    (0, (1.02, 0.98)),
    (90, (0.98, 1.02)),
    (180, (1.02, 0.98)),
    (270, (0.98, 1.02)),
])
def test_process_one_forwards_rotated_scales(tmp_path, monkeypatch, settings_file, fake_convert, rot, exp):
    scan2dxf_app.save_settings({'scanner_sx': 1.02, 'scanner_sy': 0.98})
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (p, [], rot))

    res = scan2dxf_app.process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan')

    assert fake_convert[0]['sx'] == pytest.approx(exp[0])
    assert fake_convert[0]['sy'] == pytest.approx(exp[1])
    assert res['rot_deg'] == rot


def test_process_one_explicit_scales_override_settings(tmp_path, monkeypatch, settings_file, fake_convert):
    scan2dxf_app.save_settings({'scanner_sx': 1.02, 'scanner_sy': 0.98})
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (p, [], 90))

    scan2dxf_app._process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan',
                              str(tmp_path / 'tmp'), scanner_sx=1.05, scanner_sy=0.95)

    assert fake_convert[0]['sx'] == pytest.approx(0.95)
    assert fake_convert[0]['sy'] == pytest.approx(1.05)


def test_app_imports_without_tkinter_display():
    env = dict(os.environ)
    env.pop('DISPLAY', None)
    code = 'import sys, scan2dxf_app; print("tkinter" in sys.modules)'

    out = subprocess.run([sys.executable, '-c', code], cwd=scan2dxf_app.APP_DIR, env=env,
                         capture_output=True, text=True)

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'


def test_format_calibration_result_settings_small_shift():
    text = scan2dxf_app.format_calibration_result(1.01, 0.99, 1.01, 0.99)

    assert text.startswith('Профиль сканера сохранён: X=1.0100  Y=0.9900.')
    assert 'Преобразуйте нужные сканы заново' in text
    assert 'Ctrl+S' not in text
    assert 'Изменение масштаба заметное' not in text


def test_format_calibration_result_settings_large_shift_recommends_reconvert():
    text = scan2dxf_app.format_calibration_result(1.08, 1.0, 1.08, 1.0)

    assert 'Изменение масштаба заметное (>5%)' in text
    assert '«Преобразовать в DXF»' in text
    assert 'Ctrl+S' not in text


def test_format_calibration_result_editor_mentions_save_and_large_shift():
    text = scan2dxf_app.format_calibration_result(1.10, 1.0, 1.10, 1.0, in_editor=True)

    assert 'Ctrl+S' in text
    assert 'Новые сканы будут учитывать профиль автоматически' in text
    assert 'Изменение масштаба заметное (>5%)' in text
    assert 'Преобразуйте нужные сканы заново' not in text
