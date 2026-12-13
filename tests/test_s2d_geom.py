"""The pure geometry helpers live in ``s2d.geom`` and stay re-exported from ``scan2dxf``."""
import cv2
import numpy as np
import pytest

import scan2dxf
import scan2dxf_fix
import s2d.geom as geom

HELPERS = (
    'wmed', 'tls', 'turn', 'pct',
    'path_dir', 'smooth_join', 'line_circle', 'trim_arc',
    'step_clean', 'blend_half_pts', 'band_edge', 'sliver_clean', 'jog_refine',
)
CONSTANTS = (
    'BAND_F', 'SLOT_W_MIN', 'SLOT_W_MAX',
    'MIN_LEDGE_MM', 'MAX_LEDGE_MM', 'MAX_LEDGE_LEN',
    'SLIVER_NECK_MM', 'SLIVER_PATH_MM', 'SLIVER_DEPTH_MM', 'SLIVER_ASPECT', 'SLIVER_FLANK_DEG',
)

DPI = 600.0
SC = DPI / 25.4
W, H, PAPER = 1600, 1400, 300
WOOD, LINE = 215, 90


def test_geom_exports_all_extracted_helpers():
    for name in HELPERS:
        assert callable(getattr(geom, name)), name
        assert getattr(scan2dxf, name) is getattr(geom, name), name


def test_geom_exports_the_shared_constants():
    for name in CONSTANTS:
        assert getattr(scan2dxf, name) is getattr(geom, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('rep', 'LAST_MODE', 'MIN_PART_MM2', 'FILL', 'main', 'convert', 'run', 'silhouette_A', 'say'):
        assert hasattr(scan2dxf, name), name


def _outline_mm():
    """A 40 x 30 mm plate with a semicircular bulge, a top notch and a side tab."""
    body = [
        (-20.0, -15.0), (20.0, -15.0),
        (20.0, -6.0), (24.0, -6.0), (24.0, 6.0), (20.0, 6.0),
        (20.0, 15.0),
        (12.0, 15.0), (12.0, 8.0), (4.0, 8.0), (4.0, 15.0),
        (-20.0, 15.0),
    ]
    ang = np.linspace(np.pi / 2, 3 * np.pi / 2, 120)
    bulge = np.c_[-20.0 + 6.0 * np.cos(ang), 6.0 * np.sin(ang)]
    return np.vstack([np.array(body, float), bulge])


def _make_scan(tmp_path):
    img = np.full((H, W), WOOD, np.uint8)
    img[:PAPER] = 255
    P = _outline_mm()
    cx, cy = W / 2, PAPER + (H - PAPER) / 2
    px = np.c_[cx + P[:, 0] * SC, cy - P[:, 1] * SC]
    cv2.polylines(img, [np.round(px).astype(np.int32)], True, LINE, 5)
    path = tmp_path / 'synthetic.png'
    assert scan2dxf.imwrite_u(str(path), img)
    return str(path)


def test_convert_synthetic_part_is_deterministic_and_valid(tmp_path):
    scan = _make_scan(tmp_path)
    out1, out2 = tmp_path / 'out1', tmp_path / 'out2'

    dxf1 = scan2dxf.convert(scan, str(out1), name='part', mode='lines', fallback_dpi=DPI)
    dxf2 = scan2dxf.convert(scan, str(out2), name='part', mode='lines', fallback_dpi=DPI)

    assert dxf1 == str(out1 / 'part.dxf')
    assert dxf2 == str(out2 / 'part.dxf')
    data1 = (out1 / 'part.dxf').read_bytes()
    data2 = (out2 / 'part.dxf').read_bytes()
    assert data1 == data2

    text = data1.decode('utf-8')
    assert text.startswith('0\nSECTION\n')
    assert text.endswith('0\nEOF\n')
    assert '$ACADVER' in text and 'AC1009' in text
    assert '\n70\n4\n' in text

    _, ents = scan2dxf_fix.read_dxf(str(out1 / 'part.dxf'))
    cut = [e for e in ents if e['layer'] == 'CUT']
    assert len(cut) == 1
    assert cut[0]['closed']
    P = cut[0]['pts']
    assert np.all(np.isfinite(P))
    assert np.ptp(P[:, 0]) == pytest.approx(50.0, abs=1.5)
    assert np.ptp(P[:, 1]) == pytest.approx(30.0, abs=1.5)

    report = (out1 / 'part_report.txt').read_text(encoding='utf-8')
    assert 'scale source: DPI fallback' in report
    assert 'DXF written: 1 closed CUT contours' in report
