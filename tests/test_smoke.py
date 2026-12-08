"""Smoke tests: the engine and its helpers must work on headless Linux."""
import numpy as np
import pytest


def test_core_modules_import_cleanly():
    import scan2dxf
    import scan2dxf_app
    import scan2dxf_fix

    assert callable(scan2dxf.convert)
    assert callable(scan2dxf.imread_u)
    assert hasattr(scan2dxf_fix, 'Fixer')
    assert scan2dxf_app.parse_ruler('100') == 100.0


def test_helpers_roundtrip_without_gui(tmp_path):
    import scan2dxf
    import scan2dxf_app
    import scan2dxf_fix

    img = np.zeros((16, 16), np.uint8)
    img[4:12, 6:10] = 255
    path = tmp_path / 'scan.png'
    assert scan2dxf.imwrite_u(str(path), img)
    assert np.array_equal(scan2dxf.imread_u(str(path)), img)

    assert scan2dxf_app.parse_ruler('99,9 мм') == pytest.approx(99.9)
    assert scan2dxf_app.parse_ruler('abc') is None
    assert scan2dxf_app.safe_name('C:/scans/a:b.png') == 'a_b'

    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert scan2dxf_fix.inside((5.0, 5.0), poly)
    assert not scan2dxf_fix.inside((15.0, 5.0), poly)
    assert np.allclose(scan2dxf_fix.rnd([[1.234, 2.236]]), [[1.25, 2.25]])
