---
paths:
  - "scan2dxf_app.py"
  - "**/*.bat"
  - "ИНСТРУКЦИЯ.txt"
---

# Windows entry-point rules

- Import `tkinter` lazily inside the GUI functions (`run_gui`, `open_editor`, `main`) so `scan2dxf_app` stays importable on headless Linux.
- Keep Cyrillic path handling through `imread_u` / `imwrite_u`; do not replace them with plain `cv2.imread` / `cv2.imwrite`.
- Keep `chcp 65001` in `.bat` files so Cyrillic console output works on Windows.
- Put new image or DXF logic in the core modules (`scan2dxf.py`, `scan2dxf_fix.py`), never in the GUI or batch scripts.
- Keep `Установка.bat`, `Запуск.bat` and `ИНСТРУКЦИЯ.txt` valid and in Russian.
