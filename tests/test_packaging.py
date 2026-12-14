"""Сборка под Windows: папка приложения, spec-файл и самопроверка импортов."""
import os
import subprocess
import sys

import pytest

import scan2dxf_app

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_PATH = os.path.join(REPO_ROOT, 'packaging', 'scn2cd.spec')


def _tk_available():
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    return True


tk_available = pytest.mark.skipif(not _tk_available(), reason='tkinter unavailable')


def test_app_base_dir_is_script_dir_when_not_frozen(monkeypatch):
    monkeypatch.delattr(sys, 'frozen', raising=False)

    assert scan2dxf_app.app_base_dir() == os.path.dirname(os.path.abspath(scan2dxf_app.__file__))


def test_app_base_dir_is_executable_dir_when_frozen(monkeypatch, tmp_path):
    exe = tmp_path / 'scn2cd' / 'scn2cd.exe'
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(exe))

    assert scan2dxf_app.app_base_dir() == str(exe.parent)


def test_settings_file_lives_next_to_the_app():
    assert scan2dxf_app.SETTINGS_FILE == os.path.join(scan2dxf_app.app_base_dir(), '.scan2dxf_settings.json')


def test_load_settings_reads_legacy_home_file(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(scan2dxf_app, 'SETTINGS_FILE', str(tmp_path / 'missing.json'))
    (tmp_path / '.scan2dxf_settings.json').write_text('{"scanner_sx": 1.03}', encoding='utf-8')

    assert scan2dxf_app.load_settings()['scanner_sx'] == pytest.approx(1.03)


def test_pyinstaller_spec_exists_and_points_to_the_gui_entry():
    assert os.path.isfile(SPEC_PATH)
    with open(SPEC_PATH, encoding='utf-8') as f:
        spec = f.read()

    assert 'scan2dxf_app.py' in spec
    assert "name='scn2cd'" in spec
    assert 'console=False' in spec
    assert 'upx=False' in spec
    for module in ('scan2dxf_fix', 's2d.regularize', 'skimage.morphology', 'scipy.interpolate'):
        assert module in spec, module


def test_check_imports_covers_engine_and_s2d_modules():
    for module in ('scan2dxf', 'scan2dxf_fix', 's2d.geom', 's2d.dxf_io', 's2d.crosses_and_edge', 's2d.stage_a',
                   's2d.holes_tabs', 's2d.edges', 's2d.regularize', 'scipy.spatial', 'skimage.filters'):
        assert module in scan2dxf_app.CHECK_IMPORT_MODULES, module

    assert scan2dxf_app.check_imports(include_tk=False) == []


def test_check_imports_reports_problems_without_touching_the_ok_file(tmp_path, monkeypatch):
    out = tmp_path / 'exe_ok.txt'
    monkeypatch.setattr(scan2dxf_app, 'check_imports', lambda include_tk=True: ['cv2: boom'])

    assert scan2dxf_app.main(['--check-imports', '--check-imports-out', str(out)]) == 1
    assert not out.exists()


@tk_available
def test_check_imports_writes_ok_file_for_windowed_exe(tmp_path):
    out = tmp_path / 'exe_ok.txt'

    assert scan2dxf_app.main(['--check-imports', '--check-imports-out', str(out)]) == 0
    assert out.read_text(encoding='utf-8') == 'OK\n'


@tk_available
def test_check_imports_without_out_file_still_succeeds():
    assert scan2dxf_app.main(['--check-imports']) == 0


def test_app_imports_without_tkinter():
    env = dict(os.environ)
    env.pop('DISPLAY', None)
    code = ('import os, sys, scan2dxf_app; '
            'print("tkinter" in sys.modules, os.path.isdir(scan2dxf_app.app_base_dir()))')

    out = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)

    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ['False', 'True']
