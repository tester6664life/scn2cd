"""Headless tests for the app-level opt-in DPI fallback (scans without reference crosses)."""
import os

import pytest

import scan2dxf
import scan2dxf_app


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(scan2dxf_app, 'SETTINGS_FILE', str(path))
    return path


def test_settings_defaults_enable_auto_fallback(settings_file):
    st = scan2dxf_app.load_settings()

    assert st['allow_dpi_fallback'] is True
    assert st['fallback_dpi_mode'] == 'auto'


@pytest.mark.parametrize('raw, exp', [
    ('auto', 'auto'),
    ('300', '300'),
    ('600', '600'),
    ('1200', '1200'),
    (' 1200 ', '1200'),
    ('bogus', 'auto'),
    (None, 'auto'),
])
def test_fallback_dpi_mode_is_validated(settings_file, raw, exp):
    scan2dxf_app.save_settings({'fallback_dpi_mode': raw})

    assert scan2dxf_app.load_settings()['fallback_dpi_mode'] == exp


@pytest.mark.parametrize('raw, exp', [
    (True, True),
    (False, False),
    ('false', False),
    ('no', False),
    (0, False),
    ('yes', True),
    (1, True),
])
def test_allow_dpi_fallback_is_validated(settings_file, raw, exp):
    scan2dxf_app.save_settings({'allow_dpi_fallback': raw})

    assert scan2dxf_app.load_settings()['allow_dpi_fallback'] is exp


def test_resolve_fallback_dpi_disabled_returns_none():
    assert scan2dxf_app.resolve_fallback_dpi(False, 'auto', 300.0) is None
    assert scan2dxf_app.resolve_fallback_dpi(False, '1200', 1200.0, rescaled_to_600=True) is None


def test_resolve_fallback_dpi_no_double_scaling_after_rescale():
    assert scan2dxf_app.resolve_fallback_dpi(True, '300', 300.0, rescaled_to_600=True) == 600.0
    assert scan2dxf_app.resolve_fallback_dpi(True, 'auto', 1200.0, rescaled_to_600=True) == 600.0


@pytest.mark.parametrize('img_dpi', [None, 96.0, 72.0, float('nan')])
def test_resolve_fallback_dpi_auto_defaults_to_600_for_missing_or_screen_dpi(img_dpi):
    assert scan2dxf_app.resolve_fallback_dpi(True, 'auto', img_dpi) == 600.0


def test_resolve_fallback_dpi_auto_uses_valid_scanner_metadata():
    assert scan2dxf_app.resolve_fallback_dpi(True, 'auto', 300.0) == 300.0
    assert scan2dxf_app.resolve_fallback_dpi(True, 'auto', 1200.0) == 1200.0


@pytest.mark.parametrize('mode, exp', [('300', 300.0), ('600', 600.0), ('1200', 1200.0)])
def test_resolve_fallback_dpi_explicit_mode(mode, exp):
    assert scan2dxf_app.resolve_fallback_dpi(True, mode, None) == exp


@pytest.fixture
def fake_convert(monkeypatch):
    calls = []

    def convert(path, outdir, name=None, ruler_mm=100.0, **kwargs):
        calls.append(dict(path=path, outdir=outdir, name=name, ruler=ruler_mm, **kwargs))
        return os.path.join(outdir, (name or 'scan') + '.dxf')

    monkeypatch.setattr(scan2dxf, 'convert', convert)
    monkeypatch.setattr(scan2dxf_app, 'check_scan', lambda *a, **k: [])
    return calls


def test_process_one_forwards_resolved_fallback_dpi(tmp_path, monkeypatch, settings_file, fake_convert):
    scan2dxf_app.save_settings({'allow_dpi_fallback': True, 'fallback_dpi_mode': '600'})
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (p, [], 0))

    scan2dxf_app.process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan')

    assert fake_convert[0]['fallback_dpi'] == 600.0


def test_process_one_no_double_scaling_when_prep_rescaled(tmp_path, monkeypatch, settings_file, fake_convert):
    scan2dxf_app.save_settings({'allow_dpi_fallback': True, 'fallback_dpi_mode': '300'})
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (str(tmp_path / 'prep.png'), [], 0, True))

    scan2dxf_app.process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan')

    assert fake_convert[0]['fallback_dpi'] == 600.0


def test_process_one_explicit_fallback_override(tmp_path, monkeypatch, settings_file, fake_convert):
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (p, [], 0))

    scan2dxf_app.process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan', fallback_dpi=1200.0)

    assert fake_convert[0]['fallback_dpi'] == 1200.0


def test_process_one_disabled_fallback_forwards_none(tmp_path, monkeypatch, settings_file, fake_convert):
    scan2dxf_app.save_settings({'allow_dpi_fallback': False})
    scan = tmp_path / 'scan.png'
    scan.write_bytes(b'')
    monkeypatch.setattr(scan2dxf_app, 'prep_scan', lambda p, r, t: (p, [], 0))

    scan2dxf_app.process_one(str(scan), 100.0, str(tmp_path / 'out'), 'lines', 'scan')

    assert fake_convert[0]['fallback_dpi'] is None


FALLBACK_CLEAN = (
    'scale source: DPI fallback (600.0 dpi, no cross marks)\n'
    'DXF written: 2 closed CUT contours, 0 holes\n'
    'face 1: perimeter 100 mm, deviation from scan line: median 0.1, 95% 0.2, max 0.3 mm\n'
)


def test_analyse_report_detects_dpi_fallback_and_keeps_legacy_keys():
    info = scan2dxf_app.analyse_report(FALLBACK_CLEAN)

    assert info['dpi_fallback'] is True
    for key in ('faces', 'contours', 'holes', 'gaps', 'invalid_metrics', 'missing_face_metrics'):
        assert key in info


def test_traffic_light_yellow_on_dpi_fallback_never_green():
    info = scan2dxf_app.analyse_report(FALLBACK_CLEAN)

    level, head, details = scan2dxf_app.traffic_light(info, 'lines', 'grey')

    assert level == scan2dxf_app.YELLOW
    assert 'DPI' in ' '.join(details)


def test_traffic_light_red_on_dpi_fallback_with_zero_contours():
    info = scan2dxf_app.analyse_report('scale source: DPI fallback (600.0 dpi, no cross marks)\n'
                                       'DXF written: 0 closed CUT contours, 0 holes\n')

    assert scan2dxf_app.traffic_light(info, 'lines', 'grey')[0] == scan2dxf_app.RED


def test_traffic_light_red_on_dpi_fallback_with_invalid_metrics():
    info = scan2dxf_app.analyse_report(
        'scale source: DPI fallback (600.0 dpi, no cross marks)\n'
        'DXF written: 2 closed CUT contours, 0 holes\n'
        'face 1: perimeter 100 mm, deviation from scan line: median nan, 95% inf, max nan mm\n')

    assert info['invalid_metrics'] is True
    assert scan2dxf_app.traffic_light(info, 'lines', 'grey')[0] == scan2dxf_app.RED
