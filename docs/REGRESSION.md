# Regression checks (`tools/regress.py`)

`tools/regress.py` runs the real engine on reference scans and compares the produced DXF with
the accepted results stored in `golden/`. Use it to confirm that an engine change did not move
any contour. Unit tests live in `tests/`; this harness covers full scans end to end.

## Usage

Run from anywhere (the script adds the repository root to `sys.path`):

```bash
python tools/regress.py --scans ПАПКА_СО_СКАНАМИ            # быстрый набор, около 2 минут
python tools/regress.py --scans ПАПКА --full                # все шаблоны, цветной силуэт, повёрнутые и 16-бит варианты
python tools/regress.py --scans ПАПКА --full --slow         # плюс серый скан с тенями (около 5 минут)
```

The scans folder can also be given through the `SCN2CD_SCANS` environment variable:

```bash
SCN2CD_SCANS=/path/to/scans python tools/regress.py
```

If neither `--scans` nor `SCN2CD_SCANS` is set, the script prints a usage message and exits
non-zero. `--golden` defaults to `<repo>/golden`; pass `--golden ПАПКА` to compare against
another folder.

Scans are looked up in the scans folder by filename prefix (see `CASES` in `tools/regress.py`).
`golden/` holds the accepted results.

## Reading the output

- `идентично` — the DXF matched the golden file byte for byte.
- `в допуске` — vertices moved no more than `TOL` (0.06 mm, the DXF grid step is 0.05 mm).
- `ОШИБКА` — anything else.

Any engine change should still print `ВСЁ В ПОРЯДКЕ`. If a result changed on purpose and you
accept it, copy the new DXF into `golden/` under the same name.

Besides the DXF comparison, the harness re-runs the contour editor on real `.s2d` data: it checks
that a write/read round-trip is lossless, that re-fitting long edges does not move the contour,
and that edges shifted by 0.6 mm and arcs shifted by 0.5 mm are pulled back to the scan.

## Adding a case

Add an entry to `CASES`: `(name, scan filename prefix, golden file, quick?, slow?)`.
Put the accepted DXF in `golden/` and the source scan in the scans folder.
