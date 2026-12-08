"""Надёжность: пороги T_LO/T_HI не протекают, DXF переживает сбой оверлея, светофор не бывает ложно-зелёным."""
import os
import pickle

import pytest

import scan2dxf
import scan2dxf_app


@pytest.fixture
def env_clean(monkeypatch):
    monkeypatch.delenv('T_LO', raising=False)
    monkeypatch.delenv('T_HI', raising=False)
    return monkeypatch


def _fake_stage_a(monkeypatch, seen=None):
    def run(scan, work, ruler_mm):
        if seen is not None:
            seen['T_LO'] = os.environ.get('T_LO')
            seen['T_HI'] = os.environ.get('T_HI')
        with open(os.path.join(work, 'A.pkl'), 'wb') as f:
            pickle.dump(dict(faces=[{'area': 5000.0}]), f)
    monkeypatch.setattr(scan2dxf, 'run', run)


def _fake_main(monkeypatch, overlay=True, fail_after_dxf=False):
    def main(scan, work, prefix, kerf, SX=1.0, SY=1.0):
        with open(os.path.join(work, prefix + '.dxf'), 'w') as f:
            f.write('0\nEOF\n')
        with open(os.path.join(work, prefix + '_report.txt'), 'w', encoding='utf-8') as f:
            f.write('DXF written: 2 closed CUT contours, 0 holes\n')
        if overlay:
            with open(os.path.join(work, prefix + '_overlay.png'), 'wb') as f:
                f.write(b'png')
        if fail_after_dxf:
            raise RuntimeError('overlay rendering failed')
    monkeypatch.setattr(scan2dxf, 'main', main)


def test_convert_clears_env_after_normal_run(tmp_path, env_clean):
    seen = {}
    _fake_stage_a(env_clean, seen)
    _fake_main(env_clean)

    scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines', t_lo=10, t_hi=20)

    assert seen == {'T_LO': '10', 'T_HI': '20'}
    assert 'T_LO' not in os.environ
    assert 'T_HI' not in os.environ


def test_convert_restores_previous_env_values(tmp_path, env_clean):
    env_clean.setenv('T_LO', '99')
    env_clean.setenv('T_HI', '98')
    seen = {}
    _fake_stage_a(env_clean, seen)
    _fake_main(env_clean)

    scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines', t_lo=None, t_hi=None)

    assert seen == {'T_LO': None, 'T_HI': None}
    assert os.environ['T_LO'] == '99'
    assert os.environ['T_HI'] == '98'


@pytest.mark.parametrize('prev', [None, '77'])
def test_convert_restores_env_when_stage_a_raises(tmp_path, env_clean, prev):
    if prev is not None:
        env_clean.setenv('T_LO', prev)

    def run(scan, work, ruler_mm):
        raise RuntimeError('stage A failed')

    env_clean.setattr(scan2dxf, 'run', run)

    with pytest.raises(RuntimeError):
        scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines', t_lo=5, t_hi=6)

    assert os.environ.get('T_LO') == prev
    assert 'T_HI' not in os.environ


def test_convert_propagates_error_before_dxf(tmp_path, env_clean):
    _fake_stage_a(env_clean)

    def main(*a, **k):
        raise RuntimeError('boom before dxf')

    env_clean.setattr(scan2dxf, 'main', main)

    with pytest.raises(RuntimeError):
        scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines')

    assert not (tmp_path / 'p.dxf').exists()


def test_convert_keeps_dxf_when_overlay_fails(tmp_path, env_clean):
    _fake_stage_a(env_clean)
    _fake_main(env_clean, overlay=False, fail_after_dxf=True)

    path = scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines', overlay=True)

    assert path == str(tmp_path / 'p.dxf')
    assert (tmp_path / 'p.dxf').is_file()
    assert (tmp_path / 'p_report.txt').is_file()


NAN_REPORT = (
    'DXF written: 2 closed CUT contours, 0 holes\n'
    'face 1: perimeter 100 mm, deviation from scan line: median nan, 95% inf, max nan mm\n'
)


@pytest.mark.parametrize('report', [
    NAN_REPORT,
    'DXF written: 2 closed CUT contours, 0 holes\n'
    'face 1: perimeter 100 mm, deviation from scan line: median 0.1, 95% INF, max 0.3 mm\n',
    'DXF written: 2 closed CUT contours, 0 holes\n',
    'DXF written: 2 closed CUT contours, 0 holes\nface 1: perimeter 100 mm\n',
])
def test_traffic_light_not_green_on_invalid_or_missing_metrics(report):
    info = scan2dxf_app.analyse_report(report)

    assert info['contours'] == 2
    level, head, details = scan2dxf_app.traffic_light(info, 'lines', 'grey')

    assert level == scan2dxf_app.RED
    assert 'отклонен' in (head + ' ' + ' '.join(details)).lower()


def test_analyse_report_keeps_legacy_keys():
    info = scan2dxf_app.analyse_report(NAN_REPORT)

    for key in ('faces', 'contours', 'holes', 'gaps'):
        assert key in info


def test_traffic_light_green_for_clean_report():
    report = ('DXF written: 2 closed CUT contours, 0 holes\n'
              'face 1: perimeter 100 mm, deviation from scan line: median 0.1, 95% 0.2, max 0.3 mm\n')
    info = scan2dxf_app.analyse_report(report)

    assert not info['invalid_metrics']
    assert not info['missing_face_metrics']
    assert scan2dxf_app.traffic_light(info, 'lines', 'grey')[0] == scan2dxf_app.GREEN


def test_traffic_light_accepts_legacy_info_dict():
    info = dict(faces=[dict(p95=0.1, mx=0.2)], contours=1, holes=0, gaps=0)

    assert scan2dxf_app.traffic_light(info, 'lines', None)[0] == scan2dxf_app.GREEN
