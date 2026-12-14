# -*- mode: python ; coding: utf-8 -*-
# Сборка портативного окна «Скан → DXF»: pyinstaller --noconfirm packaging/scn2cd.spec
# Результат: dist/scn2cd/scn2cd.exe (--onedir: мгновенный запуск, scipy/skimage распаковываются один раз).
import os
from importlib.util import find_spec

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))

hiddenimports = [
    'scan2dxf',
    'scan2dxf_fix',
    's2d',
    's2d.geom',
    's2d.dxf_io',
    's2d.crosses_and_edge',
    's2d.stage_a',
    's2d.holes_tabs',
    's2d.edges',
    's2d.regularize',
]
for package in ('skimage.morphology', 'skimage.filters', 'scipy.interpolate', 'scipy.spatial', 'scipy.ndimage'):
    hiddenimports += collect_submodules(package)

if find_spec('PIL') is not None:
    hiddenimports += ['PIL.ImageTk', 'PIL._tkinter_finder']

datas = collect_data_files('skimage', excludes=['**/tests/**'])

a = Analysis(
    [os.path.join(ROOT, 'scan2dxf_app.py')],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['pytest', 'ruff', 'matplotlib', 'IPython', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='scn2cd',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='scn2cd',
)
