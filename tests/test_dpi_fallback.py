"""Headless tests for the opt-in DPI fallback (scans without reference crosses)."""
import numpy as np
import pytest

import scan2dxf
import scan2dxf_fix

DPI = 600.0
SC = DPI / 25.4
W, H = 1200, 1500
PAPER = 600          # white reference-paper strip at the top (no cross marks)
WOOD = 215
LINE = 90


def _make_scan(tmp_path, w_mm=40.0, h_mm=30.0):
    img = np.full((H, W), WOOD, np.uint8)
    img[:PAPER] = 255
    x0 = (W - int(round(w_mm * SC))) // 2
    y0 = PAPER + 90
    x1 = x0 + int(round(w_mm * SC))
    y1 = y0 + int(round(h_mm * SC))
    img[y0:y1, x0:x1] = LINE
    img[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = WOOD
    path = tmp_path / 'scan.png'
    assert scan2dxf.imwrite_u(str(path), img)
    return str(path)


@pytest.mark.parametrize('bad', [0, -100, float('nan'), float('inf')])
def test_invalid_fallback_dpi_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        scan2dxf.convert('missing.png', str(tmp_path), fallback_dpi=bad)


def test_missing_crosses_without_fallback_fails(tmp_path):
    scan = _make_scan(tmp_path)
    with pytest.raises(SystemExit):
        scan2dxf.convert(scan, str(tmp_path / 'out'), mode='lines')


def test_dpi_fallback_produces_clean_output(tmp_path):
    scan = _make_scan(tmp_path)
    out = tmp_path / 'out'
    scan2dxf.convert(scan, str(out), name='part', mode='lines', fallback_dpi=DPI)

    dxf_path = out / 'part.dxf'
    s2d_path = out / 'part.s2d'
    assert dxf_path.is_file()
    assert s2d_path.is_file()

    report = (out / 'part_report.txt').read_text(encoding='utf-8')
    assert 'scale source: DPI fallback' in report

    _, ents = scan2dxf_fix.read_dxf(str(dxf_path))
    assert ents
    assert any(e['layer'] == 'CUT' for e in ents)
    assert all(e['layer'] != 'REF' for e in ents)

    with np.load(str(s2d_path)) as z:
        X0 = np.array(z['X0'], float)
    assert np.all(np.isfinite(X0))
    assert np.allclose(X0, [0.0, float(H)])

    fixer = scan2dxf_fix.Fixer(str(dxf_path), str(s2d_path))
    bg = fixer.to_bg(np.array([[0.0, 0.0], [10.0, 10.0]]))
    assert bg.shape == (2, 2)
    assert np.all(np.isfinite(bg))

    lo, hi = fixer.bounds()
    assert np.allclose(hi - lo, [40.0, 30.0], atol=1.0)
