"""Regression tests for the auto-mode fallback, the empty-DXF guard and curve hardening."""
import os
import pickle

import numpy as np
import pytest

import scan2dxf
import s2d.edges as edges


def _write_pkl(path, faces):
    with open(path, 'wb') as fh:
        pickle.dump(dict(faces=faces), fh)


def _read_faces(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)['faces']


def _fake_main(monkeypatch, dxf_bytes=b'0\nEOF\n', fail=None, seen=None):
    def main(scan, work, prefix, kerf, SX=1.0, SY=1.0):
        if seen is not None:
            seen['faces'] = _read_faces(os.path.join(work, 'A.pkl'))
        with open(os.path.join(work, prefix + '.dxf'), 'wb') as fh:
            fh.write(dxf_bytes)
        with open(os.path.join(work, prefix + '_report.txt'), 'w', encoding='utf-8') as fh:
            fh.write('DXF written: 1 closed CUT contours, 0 holes\n')
        if fail is not None:
            raise RuntimeError(fail)
    monkeypatch.setattr(scan2dxf, 'main', main)


@pytest.mark.parametrize('sil_faces', [{}, [], [{'area': 200.0}]])
def test_auto_mode_falls_back_to_line_result_when_silhouette_is_empty_or_worse(
        tmp_path, monkeypatch, sil_faces):
    line_faces = [{'area': 300.0}, {'area': 120.0}]

    def run(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), line_faces)

    def silhouette_A(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), sil_faces)

    monkeypatch.setattr(scan2dxf, 'run', run)
    monkeypatch.setattr(scan2dxf, 'silhouette_A', silhouette_A)
    seen = {}
    _fake_main(monkeypatch, seen=seen)

    path = scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='auto')

    assert path == str(tmp_path / 'p.dxf')
    assert scan2dxf.LAST_MODE == 'lines'
    assert seen['faces'] == line_faces          # the line A.pkl was restored for main()


def test_auto_mode_keeps_a_better_silhouette_result(tmp_path, monkeypatch):
    def run(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), [{'area': 150.0}])

    def silhouette_A(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), [{'area': 4200.0}])

    monkeypatch.setattr(scan2dxf, 'run', run)
    monkeypatch.setattr(scan2dxf, 'silhouette_A', silhouette_A)
    _fake_main(monkeypatch)

    scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='auto')

    assert scan2dxf.LAST_MODE == 'silhouette'


def test_auto_mode_restores_line_result_when_silhouette_exits(tmp_path, monkeypatch):
    line_faces = [{'area': 250.0}]

    def run(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), line_faces)

    def silhouette_A(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), [])
        raise SystemExit('silhouette failed')

    monkeypatch.setattr(scan2dxf, 'run', run)
    monkeypatch.setattr(scan2dxf, 'silhouette_A', silhouette_A)
    seen = {}
    _fake_main(monkeypatch, seen=seen)

    scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='auto')

    assert scan2dxf.LAST_MODE == 'lines'
    assert seen['faces'] == line_faces


def test_empty_dxf_does_not_hide_a_conversion_exception(tmp_path, monkeypatch):
    def run(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), [{'area': 5000.0}])

    monkeypatch.setattr(scan2dxf, 'run', run)
    _fake_main(monkeypatch, dxf_bytes=b'', fail='boom after an empty DXF')

    with pytest.raises(RuntimeError, match='boom after an empty DXF'):
        scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines')

    assert not (tmp_path / 'p.dxf').exists()


def test_valid_dxf_is_kept_when_post_dxf_steps_fail(tmp_path, monkeypatch):
    def run(scan, work, ruler_mm):
        _write_pkl(os.path.join(work, 'A.pkl'), [{'area': 5000.0}])

    monkeypatch.setattr(scan2dxf, 'run', run)
    _fake_main(monkeypatch, dxf_bytes=b'0\nEOF\n', fail='overlay failed')

    path = scan2dxf.convert('scan.png', str(tmp_path), name='p', mode='lines')

    assert path == str(tmp_path / 'p.dxf')
    assert (tmp_path / 'p.dxf').read_bytes() == b'0\nEOF\n'


def _curve_pts(n=40):
    ang = np.linspace(0.0, np.radians(70), n)
    return np.c_[20.0 * np.cos(ang), 20.0 * np.sin(ang)]


def test_make_curve_drops_consecutive_duplicates_instead_of_crashing_splprep():
    clean = _curve_pts()
    noisy = np.repeat(clean, 3, axis=0)          # every point repeated three times

    out = edges.make_curve({'pts': noisy}, 1, 0.0)

    assert out is not None
    assert out.shape[0] > 2
    ref = edges.make_curve({'pts': clean}, 1, 0.0)
    assert np.allclose(out, ref)


def test_make_curve_returns_none_when_too_few_unique_points_remain():
    assert edges.make_curve({'pts': np.zeros((8, 2))}, 1, 0.5) is None
    assert edges.make_curve({'pts': np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])}, 1, 0.5) is None


@pytest.mark.parametrize('width', [0.3, 0.5])
def test_make_curve_orients_a_thin_horn_outward(width):
    """A single 0.4 mm probe overshoots a sub-0.8 mm horn; three short probes do not."""
    poly = np.array([[0.0, 0.0], [width, 0.0], [width, 20.0], [0.0, 20.0]])
    ys = np.linspace(0.5, 19.5, 40)
    pts = np.c_[np.zeros_like(ys), ys]
    # the polygon winding says "into the strip": the probe has to flip it
    if width < 0.4:
        assert not edges.is_inside(np.array([0.4, 10.0]), poly)

    out = edges.make_curve({'pts': pts}, 1, 0.5, poly=poly)

    assert out is not None
    assert np.all(out[:, 0] < -0.2)              # shifted away from the strip, not through it


def test_make_curve_keeps_the_winding_when_no_polygon_is_given():
    ys = np.linspace(0.0, 10.0, 40)
    pts = np.c_[np.zeros_like(ys), ys]

    out = edges.make_curve({'pts': pts}, 1, 0.5)

    assert np.all(out[:, 0] > 0.2)               # legacy behaviour: follow sgn
