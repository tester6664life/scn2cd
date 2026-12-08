"""Golden DXF fixtures: files exist and survive a read/write round-trip without data loss."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scan2dxf_fix import read_dxf, write_dxf

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN = REPO_ROOT / 'golden'
NAMES = ['scan1.dxf', 'scan2.dxf', 'scan3.dxf', 'scan4.dxf', 'scan5.dxf', 'scan6.dxf', 'colour.dxf', 'grey.dxf']


def test_golden_files_exist():
    assert sorted(p.name for p in GOLDEN.glob('*.dxf')) == sorted(NAMES)


@pytest.mark.parametrize('name', NAMES)
def test_golden_roundtrip_is_lossless(name, tmp_path):
    src = GOLDEN / name
    prefix, ents = read_dxf(str(src))
    out = tmp_path / name
    write_dxf(str(out), prefix, ents)
    _, ents2 = read_dxf(str(out))
    assert [e['layer'] for e in ents2] == [e['layer'] for e in ents]
    assert [len(e['pts']) for e in ents2] == [len(e['pts']) for e in ents]
    for a, b in zip(ents, ents2):
        assert np.allclose(a['pts'], b['pts'])


def test_regress_help_runs():
    r = subprocess.run([sys.executable, str(REPO_ROOT / 'tools' / 'regress.py'), '--help'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '--scans' in r.stdout
