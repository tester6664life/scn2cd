# AGENTS.md

Скан -> DXF: turns a 600 dpi scan of a laser-cut plywood part into a millimetre-accurate R12 DXF
plus an overlay PNG. `scan2dxf.py` is the engine, `scan2dxf_fix.py` the GUI-free contour editor core,
`scan2dxf_app.py` the tkinter window. Users run it on Windows via `Запуск.bat`.

Rules for future sessions:

- Fresh sandbox: if `.venv` is missing, run `bash .openhands/setup.sh` first, then use `.venv/bin/ruff` and `.venv/bin/pytest`.
- Never push to `main`. Work on a branch and open a Pull Request.
- Do not break the Windows flow: `Установка.bat`, `Запуск.bat` and `ИНСТРУКЦИЯ.txt` stay valid and in Russian.
- Keep core logic importable without tkinter or a display, so it stays testable on headless Linux.
- Every new window or modal dialog in `scan2dxf_app.py` MUST call `fit_window_geometry(...)` so no controls are clipped or hidden off-screen.
- New behaviour goes into the core modules and is covered by a test in `tests/`.
- Before finishing run `ruff check .` and `pytest`; both must pass.
