"""DXF / ``.s2d`` / overlay I/O lives in ``s2d.dxf_io`` and stays re-exported from ``scan2dxf``."""
from pathlib import Path

import cv2
import numpy as np

import scan2dxf
import s2d.dxf_io as dxf_io

DPI = 600.0
SC = DPI / 25.4
W, H, PAPER = 1600, 1400, 300
WOOD, LINE = 215, 90
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 's2d_dxf_io'


def test_io_helpers_are_reexported_from_the_engine():
    for name in ('imread_u', 'imwrite_u', 'dxf', 'snap_points', 'dedup_points', 'save_s2d', 'render_overlay'):
        assert getattr(scan2dxf, name) is getattr(dxf_io, name), name


def test_engine_keeps_its_unmoved_entry_points():
    for name in ('rep', 'LAST_MODE', 'MIN_PART_MM2', 'FILL', 'say', 'run', 'silhouette_A', 'convert', 'main'):
        assert hasattr(scan2dxf, name), name


def test_imread_imwrite_roundtrip_on_a_cyrillic_path(tmp_path):
    img = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    path = tmp_path / 'скан_детали.png'

    assert scan2dxf.imwrite_u(str(path), img)
    assert np.array_equal(scan2dxf.imread_u(str(path)), img)
    assert scan2dxf.imread_u(str(tmp_path / 'нет_файла.png')) is None


def test_snap_and_dedup_thresholds():
    snapped = dxf_io.snap_points([[1.234, -2.236], [1.22, 0.024]])
    assert np.allclose(snapped, [[1.25, -2.25], [1.20, 0.00]])

    kept = dxf_io.dedup_points(np.array([[0.0, 0.0], [0.03, 0.0], [0.08, 0.0], [0.08, 5.0]]))
    assert len(kept) == 3

    closed = dxf_io.dedup_points(np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 0.02]]))
    assert len(closed) == 2


def test_dxf_writer_emits_r12_layers_snapped_vertices_and_flags(tmp_path):
    path = tmp_path / 'part.dxf'
    ents = [
        ('CUT', dxf_io.dedup_points(dxf_io.snap_points([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])), True),
        ('HOLES', dxf_io.snap_points([[1.234, 2.236]]), True),
        ('TABS', dxf_io.snap_points([[0.0, 0.0], [0.0, 1.0]]), False),
        ('REF', dxf_io.snap_points([[-2.5, 0.0], [2.5, 0.0]]), False),
    ]
    dxf_io.dxf(str(path), [('CUT', 7), ('HOLES', 3), ('TABS', 1), ('REF', 5)], ents)

    text = path.read_text()
    assert text.startswith('0\nSECTION\n')
    assert text.endswith('0\nEOF\n')
    pairs = list(zip(text.splitlines()[0::2], text.splitlines()[1::2]))

    assert pairs[pairs.index(('9', '$ACADVER')) + 1] == ('1', 'AC1009')
    assert pairs[pairs.index(('9', '$INSUNITS')) + 1] == ('70', '4')
    assert [pairs[i + 1][1] for i, pr in enumerate(pairs) if pr == ('0', 'POLYLINE')] == ['CUT', 'HOLES', 'TABS', 'REF']
    assert [pairs[i + 6][1] for i, pr in enumerate(pairs) if pr == ('0', 'POLYLINE')] == ['1', '1', '0', '0']
    for name in ('CUT', 'HOLES', 'TABS', 'REF'):
        assert ('2', name) in pairs

    assert ('10', '1.250') in pairs and ('20', '2.250') in pairs
    assert ('10', '0.000') in pairs and ('20', '0.000') in pairs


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


def _make_scan(path):
    img = np.full((H, W), WOOD, np.uint8)
    img[:PAPER] = 255
    P = _outline_mm()
    cx, cy = W / 2, PAPER + (H - PAPER) / 2
    px = np.c_[cx + P[:, 0] * SC, cy - P[:, 1] * SC]
    cv2.polylines(img, [np.round(px).astype(np.int32)], True, LINE, 5)
    assert scan2dxf.imwrite_u(str(path), img)
    return str(path)


def test_convert_matches_the_pre_refactor_golden(tmp_path):
    scan = _make_scan(tmp_path / 'scan.png')
    out = tmp_path / 'out'

    dxf_path = scan2dxf.convert(scan, str(out), name='part', mode='lines', fallback_dpi=DPI)

    assert dxf_path == str(out / 'part.dxf')
    assert (out / 'part_overlay.png').is_file()
    assert (out / 'part.dxf').read_bytes() == (FIXTURES / 'part.dxf').read_bytes()
    assert (out / 'part_report.txt').read_bytes() == (FIXTURES / 'part_report.txt').read_bytes()
    with np.load(out / 'part.s2d') as got, np.load(FIXTURES / 'part.s2d') as ref:
        assert sorted(got.files) == sorted(ref.files)
        for key in ref.files:
            assert np.array_equal(got[key], ref[key]), key
