#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Скан -> DXF: простое окно для scan2dxf.py.

Запуск: двойной щелчок по «Запуск.bat» (Windows) либо  python scan2dxf_app.py [скан1.png скан2.png ...]
Файлы можно перетащить на «Запуск.bat»: они сразу появятся в списке.

Логика (проверка скана, понятные ошибки, «светофор») не зависит от tkinter и проверяется отдельно.
"""
import os, sys, re, json, math, io, traceback, threading, queue, contextlib, subprocess, base64, tempfile, shutil


def app_base_dir():
    """Папка приложения: рядом с .exe в собранной версии (PyInstaller), иначе папка скрипта."""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


APP_DIR = app_base_dir()
# В сборке PyInstaller модули лежат во внутренней папке, а .exe — уровнем выше; нужны оба пути.
for _path in (APP_DIR, os.path.dirname(os.path.abspath(__file__))):
    if _path not in sys.path:
        sys.path.insert(0, _path)

SETTINGS_FILE = os.path.join(APP_DIR, '.scan2dxf_settings.json')
IMG_EXT = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')
STD_DPI = (150, 200, 300, 400, 600, 1200)

MODES = [
    ('auto', 'Автоматически'),
    ('lines', 'Лист с прорезанными деталями'),
    ('silhouette', 'Отдельные детали (на тёмном фоне)'),
]
MODE_LABELS = {value: label for value, label in MODES}
MODE_VALUES = {label: value for value, label in MODES}

GREEN, YELLOW, RED = 'green', 'yellow', 'red'
LEVEL_RANK = {GREEN: 0, YELLOW: 1, RED: 2}
LEVEL_BG = {GREEN: '#d8f3d8', YELLOW: '#fff1bf', RED: '#f8d0d0'}
LEVEL_TITLE = {GREEN: 'Готово', YELLOW: 'Готово — рекомендуется проверка', RED: 'Ошибка'}


def _engine():
    import scan2dxf as S
    return S


# ----------------------------------------------------------------------------------------------------------------
# настройки
# ----------------------------------------------------------------------------------------------------------------
SCALE_MIN, SCALE_MAX = 0.5, 2.0
FALLBACK_DPI_LABELS = {'auto': 'Авто', '600': '600', '300': '300', '1200': '1200'}
FALLBACK_DPI_VALUES = {v: k for k, v in FALLBACK_DPI_LABELS.items()}
FALLBACK_DPI_MODES = tuple(FALLBACK_DPI_LABELS)


def _valid_scale(value):
    """Масштаб сканера: конечное число в 0.5..2.0. Некорректное значение -> 1.0, крайние подрезаем по границам."""
    try: v = float(value)
    except (TypeError, ValueError): return 1.0
    if not math.isfinite(v): return 1.0
    return min(SCALE_MAX, max(SCALE_MIN, v))


def _valid_dpi_mode(value):
    v = str(value).strip().lower()
    return v if v in FALLBACK_DPI_MODES else 'auto'


def _valid_bool(value, default=True):
    if isinstance(value, bool): return value
    if isinstance(value, str): return value.strip().lower() not in ('', '0', 'false', 'no', 'off')
    if isinstance(value, (int, float)): return bool(value)
    return default


def load_settings():
    d = {'ruler_mm': '100', 'mode': 'auto', 'outdir': '', 'last_dir': '', 'scanner_sx': 1.0, 'scanner_sy': 1.0,
         'allow_dpi_fallback': True, 'fallback_dpi_mode': 'auto'}
    # Старое место настроек (~/.scan2dxf_settings.json) читаем как резерв, чтобы калибровки не потерялись.
    for path in (SETTINGS_FILE, os.path.join(os.path.expanduser('~'), '.scan2dxf_settings.json')):
        try:
            with open(path, encoding='utf-8') as f: d.update(json.load(f))
            break
        except Exception:
            pass
    d['scanner_sx'] = _valid_scale(d.get('scanner_sx'))
    d['scanner_sy'] = _valid_scale(d.get('scanner_sy'))
    d['allow_dpi_fallback'] = _valid_bool(d.get('allow_dpi_fallback'))
    d['fallback_dpi_mode'] = _valid_dpi_mode(d.get('fallback_dpi_mode'))
    return d


def save_settings(d):
    try:
        with open(SETTINGS_FILE, 'w', encoding='utf-8') as f: json.dump(d, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def parse_ruler(text):
    """'100', '99,9', ' 100.0 мм' -> float; None, если это не число или оно нелепое."""
    t = str(text).strip().lower().replace('мм', '').replace('mm', '').replace(',', '.').strip()
    try: v = float(t)
    except ValueError: return None
    return v if 20.0 <= v <= 1000.0 else None


def parse_mm(text):
    """'148,9', ' 148.9 мм' -> float; None, если это не число или не конечное значение."""
    t = str(text).strip().lower().replace('мм', '').replace('mm', '').replace(',', '.').strip()
    try: v = float(t)
    except ValueError: return None
    return v if math.isfinite(v) else None


def format_calibration_status(sx, sy):
    """Текст статуса калибровки сканера и признак, что поправки по осям заданы."""
    calibrated = abs(float(sx) - 1.0) > 1e-4 or abs(float(sy) - 1.0) > 1e-4
    if calibrated:
        return 'Откалиброван: X=%.4f  Y=%.4f' % (sx, sy), True
    return 'Не откалиброван (X=1.0000  Y=1.0000) — можно пропустить', False


def format_calibration_result(sx, sy, fx=1.0, fy=1.0, in_editor=False):
    """Текст подтверждения после калибровки X/Y: что сохранено и что делать дальше.

    fx/fy — насколько изменился масштаб открытого чертежа или профиля (1.0 = без изменений).
    """
    text = 'Профиль сканера сохранён: X=%.4f  Y=%.4f.' % (sx, sy)
    if in_editor:
        text += (' Открытый чертёж отмасштабирован — не забудьте Сохранить (Ctrl+S).'
                 ' Новые сканы будут учитывать профиль автоматически.')
    else:
        text += ' Преобразуйте нужные сканы заново, чтобы применить новый масштаб.'
    if max(abs(float(fx) - 1.0), abs(float(fy) - 1.0)) > 0.05:
        text += (' Изменение масштаба заметное (>5%): рекомендуем заново нажать «Преобразовать в DXF»,'
                 ' чтобы пазы и фильтры деталей пересчитались в правильном масштабе.')
    return text


def resolve_scan_axes(scanner_sx, scanner_sy, rot_deg=0):
    """Поправки сканера по осям с учётом поворота листа. -> (sx, sy).

    При повороте на 90/270 градусов каретка и датчик сканера меняются местами,
    поэтому поправки X и Y тоже меняются местами.
    """
    if rot_deg % 180 == 90: return scanner_sy, scanner_sx
    return scanner_sx, scanner_sy


def resolve_fallback_dpi(allow_fallback, fallback_mode, img_dpi, rescaled_to_600=False):
    """DPI для режима «без перекрестий» или None, если режим выключен.

    Если prep_scan уже привёл изображение к 600 dpi, возвращаем 600.0: иначе движок
    применит масштаб второй раз.
    """
    if not allow_fallback: return None
    if rescaled_to_600: return 600.0
    mode = str(fallback_mode).strip().lower()
    if mode in ('300', '600', '1200'): return float(mode)
    try: v = float(img_dpi)
    except (TypeError, ValueError): return 600.0
    return v if math.isfinite(v) and v > 120 else 600.0


def read_img_dpi(path):
    """DPI из метаданных PNG/JPEG. -> float или None, если метаданных нет."""
    try:
        with open(path, 'rb') as f:
            head = f.read(8)
            if head == b'\x89PNG\r\n\x1a\n':
                while True:
                    hdr = f.read(8)
                    if len(hdr) < 8: return None
                    length = int.from_bytes(hdr[:4], 'big'); ctype = hdr[4:8]
                    if ctype == b'pHYs':
                        data = f.read(length)
                        if len(data) >= 9 and data[8] == 1:
                            dpi = int.from_bytes(data[:4], 'big') * 0.0254
                            return dpi if math.isfinite(dpi) and dpi > 0 else None
                        return None
                    if ctype in (b'IDAT', b'IEND'): return None
                    f.seek(length + 4, 1)
            if head[:2] == b'\xff\xd8':
                f.seek(2)
                while True:
                    b = f.read(1)
                    if not b: return None
                    if b != b'\xff': continue
                    marker = f.read(1)
                    while marker == b'\xff': marker = f.read(1)
                    if not marker: return None
                    m = marker[0]
                    if m in (0xd8, 0xd9) or 0xd0 <= m <= 0xd7: continue
                    ln = int.from_bytes(f.read(2), 'big')
                    if ln < 2: return None
                    data = f.read(ln - 2)
                    if m == 0xe0 and data.startswith(b'JFIF\x00') and len(data) >= 12:
                        units = data[7]; xd = int.from_bytes(data[8:10], 'big')
                        if xd <= 0: return None
                        return float(xd) if units == 1 else (xd * 2.54 if units == 2 else None)
                    if m == 0xda: return None
    except Exception:
        return None
    return None


def calibrate_from_segments(p1x, p2x, real_x, p1y, p2y, real_y, cur_sx=1.0, cur_sy=1.0, rot_deg=0):
    """Калибровка X/Y по двум кликам и двум размерам со штангенциркуля. -> (fx, fy, new_sx, new_sy).

    p1x/p2x - две точки на ширине детали (по X), p1y/p2y - на высоте (по Y).
    fx/fy - поправка открытого чертежа, new_sx/new_sy - накопленный профиль сканера.
    """
    import scan2dxf_fix as FX
    dxf_x = abs(float(p2x[0]) - float(p1x[0]))
    dxf_y = abs(float(p2y[1]) - float(p1y[1]))
    if dxf_x < 1.0:
        raise FX.FixError('Точки по X стоят слишком близко друг к другу (%.2f мм на чертеже). Кликните по разным краям детали.' % dxf_x)
    if dxf_y < 1.0:
        raise FX.FixError('Точки по Y стоят слишком близко друг к другу (%.2f мм на чертеже). Кликните по разным краям детали.' % dxf_y)
    new_sx, new_sy = FX.compute_scanner_scales(dxf_x, real_x, dxf_y, real_y, cur_sx=cur_sx, cur_sy=cur_sy, rot_deg=rot_deg)
    return float(real_x) / dxf_x, float(real_y) / dxf_y, new_sx, new_sy


# ----------------------------------------------------------------------------------------------------------------
# проверка скана до запуска
# ----------------------------------------------------------------------------------------------------------------
def check_scan(path, ruler_mm, skip_dpi=False, allow_dpi_fallback=None):
    """Возвращает список (уровень, текст). Уровень YELLOW = предупреждение, RED = дальше идти нельзя."""
    import numpy as np, cv2
    S = _engine()
    msgs = []
    ext = os.path.splitext(path)[1].lower()
    if not os.path.isfile(path):
        return [(RED, 'Файл не найден.')]
    if ext not in IMG_EXT:
        return [(RED, 'Этот тип файла не подходит (%s). Нужен PNG или TIFF.' % (ext or 'без расширения'))]
    g = S.imread_u(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return [(RED, 'Не удалось открыть файл как изображение. Он повреждён или это не скан.')]
    if len(np.unique(g[::7, ::7])) <= 4:
        msgs.append((YELLOW, 'Скан сохранён как 1-битный «чёрно-белый»: край получится зубчатым и менее точным. '
                             'Сканируйте в режиме «Оттенки серого» или «Цвет».'))
    if ext in ('.jpg', '.jpeg'):
        msgs.append((YELLOW, 'JPEG слегка искажает край. Лучше сохранять скан в PNG или TIFF.'))
    # масштаб по перекрестиям: ловит неверно введённое расстояние между ними и низкое разрешение
    pts = None
    for finder in (S.find_crosses, S.find_crosses_any):
        try: pts = finder(g); break
        except (SystemExit, Exception): pts = None
    if pts is None:
        if allow_dpi_fallback is None: allow_dpi_fallback = bool(load_settings().get('allow_dpi_fallback', True))
        if allow_dpi_fallback:
            msgs.append((YELLOW, 'Перекрестия не найдены: масштаб будет определён по DPI скана. '
                                 'Проверьте размеры готового DXF и при необходимости уточните через «Калибровка X/Y».'))
        else:
            msgs.append((RED, 'Не найдены два перекрестия для масштаба. Включите «Без перекрестий — масштаб по DPI» '
                              'или отсканируйте лист с перекрестиями.'))
    elif not skip_dpi:
        d = float(np.hypot(*(np.asarray(pts[1]) - np.asarray(pts[0]))))
        dpi = d / ruler_mm * 25.4
        near = min(STD_DPI, key=lambda s: abs(s - dpi))
        dist600 = d * 25.4 / 600.0
        if abs(near - dpi) / near > 0.06:
            msgs.append((YELLOW, 'Расстояние между перекрестиями по скану соответствует примерно %d dpi, а это необычное значение. '
                                 'Проверьте число в поле «Расстояние между перекрестиями»: если скан сделан на 600 dpi, '
                                 'то по изображению там около %.0f мм. Неверное число даст неверные размеры всей детали.' % (dpi, dist600)))
        elif near < 500:
            msgs.append((YELLOW, 'По введённому расстоянию между перекрестиями выходит около %d dpi. Либо скан сделан с низким разрешением '
                                 '(нужно 600 dpi), либо в поле введено неверное число: при 600 dpi там около %.0f мм. '
                                 'Неверное число даст неверные размеры всей детали.' % (near, dist600)))
    return msgs


def _cross_dist(g, which):
    """расстояние между перекрестиями в пикселях: which='top' (перекрестия в верхней полосе, как в шаблонах) или 'any' (где угодно), либо None"""
    import numpy as np
    S = _engine()
    try:
        a, b = (S.find_crosses if which == 'top' else S.find_crosses_any)(g)
        return float(np.hypot(*(np.asarray(b) - np.asarray(a))))
    except (SystemExit, Exception):
        return None


def prep_scan(path, ruler_mm, tmpdir):
    """Движок настроен на скан 600 dpi с перекрестиями в верхней полосе листа. Если лист лежал повёрнутым или разрешение другое
    (300, 400, 1200 dpi), подбираем поворот и масштаб, при которых расстояние между перекрестиями выходит как у 600 dpi, и кладём
    исправленную копию во временную папку. Обычный скан не трогаем: возвращается тот же путь.
    -> (путь, [пояснения], угол поворота 0/90/180/270)"""
    import numpy as np, cv2
    S = _engine()
    g = S.imread_u(path, cv2.IMREAD_GRAYSCALE)
    if g is None: return path, [], 0
    exp = ruler_mm * 600.0 / 25.4
    ok = lambda d: d is not None and abs(d / exp - 1) < 0.04
    if ok(_cross_dist(g, 'top')): return path, [], 0
    rots = [(None, 0), (cv2.ROTATE_90_CLOCKWISE, 90), (cv2.ROTATE_180, 180), (cv2.ROTATE_90_COUNTERCLOCKWISE, 270)]

    def apply(k, code, deg):
        im = S.imread_u(path, cv2.IMREAD_COLOR)
        if k != 1.0: im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if code is not None: im = cv2.rotate(im, code)
        os.makedirs(tmpdir, exist_ok=True)
        tmp = os.path.join(tmpdir, 'prep.png'); S.imwrite_u(tmp, im)
        notes = []
        if code is not None: notes.append('Перекрестия на скане были не сверху: программа повернула лист так, чтобы они оказались вверху. Чертёж получится в этой ориентации.')
        if k != 1.0: notes.append('Разрешение скана около %d dpi: программа привела его к 600 dpi. Для лучшей точности сканируйте сразу на 600 dpi.' % round(600 / k))
        return tmp, notes, deg

    def variant(k, code):
        gs = g if k == 1.0 else cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        return gs if code is None else cv2.rotate(gs, code)

    for code, deg in rots[1:]:                       # лист лежал боком или вверх ногами (разрешение 600 dpi)
        if ok(_cross_dist(variant(1.0, code), 'top')): return apply(1.0, code, deg)
    if ok(_cross_dist(g, 'any')): return path, [], 0    # перекрестия где-то на листе: режим «детали выдавлены»
    for k in (0.5, 1.0, 0.75, 1.5, 2.0, 0.25):       # другое разрешение
        for code, deg in rots:
            if k == 1.0 and code is None: continue
            gr = variant(k, code)
            if ok(_cross_dist(gr, 'top')) or (code is None and ok(_cross_dist(gr, 'any'))): return apply(k, code, deg)
    return path, [], 0


def silhouette_kind(path):
    """'colour' или 'grey': как и в движке, цветной скан отделяет деталь по насыщенности дерева (тени на нём почти не мешают)."""
    import numpy as np, cv2
    S = _engine()
    im = S.imread_u(path, cv2.IMREAD_COLOR)
    if im is None: return 'grey'
    sat = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1]
    return 'colour' if np.percentile(sat[::4, ::4], 99) > 60 else 'grey'


# ----------------------------------------------------------------------------------------------------------------
# понятные сообщения об ошибках и «светофор»
# ----------------------------------------------------------------------------------------------------------------
def explain_error(text):
    t = str(text)
    if 'cross marks not found' in t:
        return ('Не нашёл два перекрестия, по которым задаётся масштаб. Проверьте: оба перекрестия попали в скан и чёткие; '
                'скан не пересвечен (белый фон должен быть светло-серым, а не белым «в ноль»); в драйвере сканера '
                'выключены автоконтраст и «улучшение»; разрешение 600 dpi.')
    if 'cannot read image' in t:
        return 'Не удалось открыть файл как изображение.'
    if 'PermissionError' in t or 'Permission denied' in t or 'Errno 13' in t:
        return 'Нет прав записи в папку результата. Выберите другую папку кнопкой «Другая папка…».'
    if 'No space left' in t or 'Errno 28' in t:
        return 'На диске не хватило места для результата.'
    if 'MemoryError' in t:
        return 'Не хватило памяти. Закройте лишние программы или сканируйте с разрешением 600 dpi, а не выше.'
    return ('Не удалось обработать этот скан. Подробности сохранены в файле «имя_ошибка.txt» рядом с результатом: '
            'пришлите его разработчику вместе со сканом.')


def analyse_report(report):
    """Разбор отчёта движка: число деталей/отверстий, отклонения, длинные непрожжённые места."""
    faces = []
    for m in re.finditer(r'face (\d+): perimeter ([\d.]+) mm, deviation from scan line: median ([\d.]+), 95% ([\d.]+), max ([\d.]+) mm', report):
        faces.append(dict(id=int(m.group(1)), per=float(m.group(2)), med=float(m.group(3)), p95=float(m.group(4)), mx=float(m.group(5))))
    invalid_metrics = bool(re.search(r'deviation from scan line:[^\n]*\b(nan|inf)\b', report, re.IGNORECASE))
    m = re.search(r'DXF written: (\d+) closed CUT contours, (\d+) holes', report)
    n_c, n_h = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    m = re.search(r'longer unlit stretches[^:]*: (\d+)', report)
    n_gap = int(m.group(1)) if m else 0
    missing_face_metrics = n_c > 0 and not faces
    dpi_fallback = 'scale source: DPI fallback' in report
    return dict(faces=faces, contours=n_c, holes=n_h, gaps=n_gap,
                invalid_metrics=invalid_metrics, missing_face_metrics=missing_face_metrics, dpi_fallback=dpi_fallback)


def traffic_light(info, mode_used, kind):
    """-> (уровень, итоговая фраза, [подробности])"""
    det = []
    level = GREEN
    if info['contours'] == 0:
        return RED, 'Деталей на скане не найдено.', ['Проверьте, что линии контура видны и режим выбран верно.']
    if info.get('invalid_metrics') or info.get('missing_face_metrics'):
        return RED, 'Не удалось проверить отклонение контура от скана.', [
            'В отчёте нет корректных данных об отклонении контура: значения nan/inf или строки «deviation from scan line» отсутствуют. '
            'Такой результат нельзя считать проверенным. Проверьте изображение и при необходимости переделайте скан.']
    p95 = max([f['p95'] for f in info['faces']] or [0.0]); mx = max([f['mx'] for f in info['faces']] or [0.0])
    if p95 > 0.5 or mx > 2.5:
        level = YELLOW
        det.append('Местами контур заметно смещён от оси линии на скане (до %.1f мм). Проверьте изображение и при необходимости поправьте в редакторе.' % mx)
    if info['gaps'] > 0:
        level = YELLOW
        det.append('На линии есть длинные непрожжённые участки (%d шт.): контур там дорисован, проверьте.' % info['gaps'])
    if mode_used == 'silhouette':
        det.append('Режим «детали выдавлены»: контур взят по краю детали.')
        if kind == 'grey':
            level = YELLOW
            det.append('Скан серый, и детали лежат без шаблона: тени могут сместить контур, особенно в узких пазах и у выступов. '
                       'Проверьте изображение. Для надёжного результата сканируйте цветным на чёрной матовой бумаге при закрытой крышке.')
    head = 'Деталей: %d, отверстий: %d. Расхождение с осью выжженной линии: до %.2f мм (95%% точек; учитывает ширину прожога).' % (info['contours'], info['holes'], p95)
    if info.get('dpi_fallback') and level != RED:
        level = YELLOW
        det.append('Без эталонных перекрестий (по DPI): проверьте размеры и при необходимости уточните через «Калибровка X/Y».')
    return level, head, det


def worst(a, b): return a if LEVEL_RANK[a] >= LEVEL_RANK[b] else b


# ----------------------------------------------------------------------------------------------------------------
# обработка одного скана
# ----------------------------------------------------------------------------------------------------------------
def safe_name(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r'[\\/:*?"<>|]+', '_', base).strip() or 'scan'


def process_one(path, ruler_mm, outdir, mode='auto', name=None, scanner_sx=None, scanner_sy=None,
                fallback_dpi=None, allow_dpi_fallback=None, fallback_dpi_mode=None):
    """Обёртка: временная папка для исправленной копии скана всегда удаляется.
    scanner_sx/scanner_sy: поправки сканера; None -> берутся из настроек.
    fallback_dpi: готовый DPI для режима «без перекрестий»; None -> вычислить из настроек."""
    tmpdir = tempfile.mkdtemp(prefix='s2d_prep_')
    try: return _process_one(path, ruler_mm, outdir, mode, name, tmpdir, scanner_sx, scanner_sy,
                             fallback_dpi, allow_dpi_fallback, fallback_dpi_mode)
    finally: shutil.rmtree(tmpdir, ignore_errors=True)


def _process_one(path, ruler_mm, outdir, mode, name, tmpdir, scanner_sx=None, scanner_sy=None,
                 fallback_dpi=None, allow_dpi_fallback=None, fallback_dpi_mode=None):
    """Полный цикл для одного файла. Никогда не бросает исключений: всё в словаре результата."""
    S = _engine()
    st = load_settings()
    if scanner_sx is None: scanner_sx = st.get('scanner_sx', 1.0)
    if scanner_sy is None: scanner_sy = st.get('scanner_sy', 1.0)
    if allow_dpi_fallback is None: allow_dpi_fallback = bool(st.get('allow_dpi_fallback', True))
    if fallback_dpi_mode is None: fallback_dpi_mode = st.get('fallback_dpi_mode', 'auto')
    name = name or safe_name(path)
    res = dict(file=path, name=name, outdir=outdir, ruler=ruler_mm, dxf=None, s2d=None, overlay=None, level=GREEN, head='', details=[], rot_deg=0)
    # убрать результаты прошлого запуска: иначе при ошибке в папке останется устаревший DXF
    for suf in ('.dxf', '.s2d', '_overlay.png', '_report.txt', '_ошибка.txt'):
        try: os.remove(os.path.join(outdir, name + suf))
        except OSError: pass
    use_path, notes, rot_deg, rescaled = path, [], 0, False
    try:
        prep = prep_scan(path, ruler_mm, tmpdir)
        use_path, notes, rot_deg = prep[0], prep[1], prep[2]
        rescaled = bool(prep[3]) if len(prep) > 3 else (use_path != path)
    except Exception:
        use_path, notes, rot_deg, rescaled = path, [], 0, False
    res['rot_deg'] = rot_deg
    if fallback_dpi is None:
        fallback_dpi = resolve_fallback_dpi(allow_dpi_fallback, fallback_dpi_mode, read_img_dpi(path),
                                            rescaled_to_600=rescaled)
    try:
        checks = check_scan(path, ruler_mm, skip_dpi=(use_path != path), allow_dpi_fallback=allow_dpi_fallback)
    except Exception:
        checks = []
    res['details'].extend(notes)
    for lv, tx in checks:
        res['level'] = worst(res['level'], lv); res['details'].append(tx)
    if any(lv == RED for lv, _ in checks):
        res['head'] = LEVEL_TITLE[RED]; res['level'] = RED
        return res
    buf = io.StringIO(); err = None
    sx, sy = resolve_scan_axes(scanner_sx, scanner_sy, rot_deg)
    with contextlib.redirect_stdout(buf):
        try:
            dxf = S.convert(use_path, outdir, name, ruler_mm, mode=mode, sx=sx, sy=sy, fallback_dpi=fallback_dpi)
        except SystemExit as e:
            err = str(e.code) if e.code is not None else 'exit'
        except MemoryError:
            err = 'MemoryError'
        except Exception:
            err = traceback.format_exc()
    if err is not None:
        try:
            os.makedirs(outdir, exist_ok=True)
            with open(os.path.join(outdir, name + '_ошибка.txt'), 'w', encoding='utf-8') as f:
                f.write('Файл: %s\nРасстояние между перекрестиями: %s мм\nРежим: %s\n\n%s\n\n--- журнал ---\n%s\n' % (path, ruler_mm, mode, err, buf.getvalue()))
        except Exception:
            pass
        res.update(level=RED, head=LEVEL_TITLE[RED], details=[explain_error(err)] + res['details'])
        return res
    res['dxf'] = dxf
    s2d = os.path.join(outdir, name + '.s2d'); res['s2d'] = s2d if os.path.isfile(s2d) else None
    ov = os.path.join(outdir, name + '_overlay.png')
    res['overlay'] = ov if os.path.isfile(ov) else None
    try:
        with open(os.path.join(outdir, name + '_report.txt'), encoding='utf-8') as f: report = f.read()
    except Exception:
        report = ''
    mode_used = getattr(S, 'LAST_MODE', None)
    kind = None
    if mode_used == 'silhouette':
        try: kind = silhouette_kind(use_path)
        except Exception: kind = 'grey'
    lv, head, det = traffic_light(analyse_report(report), mode_used, kind)
    res['level'] = worst(res['level'], lv)
    res['head'] = head
    res['details'] = det + res['details']
    try:
        if res['s2d']:
            import scan2dxf_fix as FX
            nfl = len(FX.Fixer(dxf, res['s2d']).suspects())
            if nfl: res['details'].append('Программа отметила участков для проверки: %d. Откройте «Редактор контура и масштаба…» и нажмите «Следующий участок».' % nfl)
    except Exception:
        pass
    if res['level'] == GREEN:
        res['details'].append('Откройте изображение и убедитесь, что красная линия идёт по краю детали.')
    return res


def collect_images(folder):
    try: names = sorted(os.listdir(folder))
    except OSError: return []
    return [os.path.join(folder, n) for n in names if n.lower().endswith(IMG_EXT) and '_overlay' not in n.lower()]


def default_outdir(path):
    return os.path.join(os.path.dirname(os.path.abspath(path)), 'DXF')


def open_path(p):
    try:
        if sys.platform.startswith('win'): os.startfile(p)
        elif sys.platform == 'darwin': subprocess.Popen(['open', p])
        else: subprocess.Popen(['xdg-open', p])
    except Exception:
        pass


def preview_png_b64(path, box=(520, 520)):
    """Уменьшенный PNG для tkinter.PhotoImage без Pillow: масштабируем средствами OpenCV."""
    import cv2, numpy as np
    S = _engine()
    im = S.imread_u(path, cv2.IMREAD_COLOR)
    if im is None: return None
    h, w = im.shape[:2]; k = min(box[0] / w, box[1] / h, 1.0)
    if k < 1.0: im = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.png', im)
    return base64.b64encode(enc.tobytes()).decode('ascii') if ok else None


# ----------------------------------------------------------------------------------------------------------------
# окно
# ----------------------------------------------------------------------------------------------------------------
def compute_window_box(req_w, req_h, screen_w, screen_h, preferred_w=None, preferred_h=None, margin_w=40, margin_h=88):
    """Размер и положение окна: не больше экрана, не меньше содержимого, по центру."""
    max_w = max(320, int(screen_w) - margin_w)
    max_h = max(240, int(screen_h) - margin_h)
    w = min(max(int(req_w), int(preferred_w or req_w)), max_w)
    h = min(max(int(req_h), int(preferred_h or req_h)), max_h)
    x = max(0, (int(screen_w) - w) // 2)
    y = max(0, (int(screen_h) - h) // 2)
    min_w = min(int(req_w), max_w)
    min_h = min(int(req_h), max_h)
    return w, h, x, y, min_w, min_h


def fit_window_geometry(win, preferred_w=None, preferred_h=None, margin_w=40, margin_h=88):
    """Подогнать окно под содержимое и экран, чтобы нижние кнопки не уезжали за край."""
    win.update_idletasks()
    w, h, x, y, min_w, min_h = compute_window_box(
        win.winfo_reqwidth(), win.winfo_reqheight(), win.winfo_screenwidth(), win.winfo_screenheight(),
        preferred_w=preferred_w, preferred_h=preferred_h, margin_w=margin_w, margin_h=margin_h)
    win.geometry('%dx%d+%d+%d' % (w, h, x, y))
    win.minsize(min_w, min_h)


def run_gui(initial_files=(), start_mainloop=True):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    st = load_settings()
    root = tk.Tk()
    root.title('Скан → DXF')

    files = []            # пути к сканам
    results = []          # словари process_one
    state = dict(busy=False, q=None, photo=None, outdir=st.get('outdir') or '', last_rot_deg=0)

    ruler_var = tk.StringVar(value=str(st.get('ruler_mm', '100')))
    mode_var = tk.StringVar(value=MODE_LABELS.get(st.get('mode', 'auto'), MODE_LABELS['auto']))
    out_var = tk.StringVar()
    status_var = tk.StringVar(value='Добавьте сканы и нажмите «Преобразовать в DXF».')
    cal_var = tk.StringVar()
    badge_var = tk.StringVar()

    style = ttk.Style(root)
    style.configure('Card.TLabelframe', padding=(10, 6))
    style.configure('Card.TLabelframe.Label', font=('', 10, 'bold'))
    style.configure('Primary.TLabelframe.Label', font=('', 10, 'bold'), foreground='#1b5e20')
    style.configure('Primary.TButton', font=('', 10, 'bold'), padding=(10, 5))

    left = ttk.Frame(root, padding=(12, 10)); left.pack(side='left', fill='y')
    right = ttk.Frame(root, padding=(12, 10)); right.pack(side='left', fill='both', expand=True)

    nb = ttk.Notebook(left); nb.pack(fill='both', expand=True)
    tab_work = ttk.Frame(nb, padding=(2, 6)); tab_settings = ttk.Frame(nb, padding=(2, 6))
    nb.add(tab_work, text='Работа'); nb.add(tab_settings, text='Настройки')

    # --- вкладка «Работа»: простой линейный сценарий 1 -> 2 -> 3 -> 4
    card1 = ttk.LabelFrame(tab_work, text=' 1. Сканы ', style='Card.TLabelframe'); card1.pack(fill='x')
    fl = tk.Listbox(card1, width=44, height=6, activestyle='none'); fl.pack(fill='x', pady=(2, 4))
    fb = ttk.Frame(card1); fb.pack(fill='x')

    def refresh_out():
        if state['outdir']:
            p = state['outdir'].rstrip('\\/')
            short = p if len(p) <= 30 else '…' + p[-29:]
            out_var.set('Папка: ' + short)
        else:
            out_var.set('Папка: Рядом со сканом')

    def refresh_files():
        fl.delete(0, 'end')
        for p in files: fl.insert('end', os.path.basename(p))
        refresh_out()

    def add_files(paths):
        for p in paths:
            p = os.path.abspath(p)
            if os.path.isdir(p):
                for q in collect_images(p):
                    if q not in files: files.append(q)
            elif p not in files: files.append(p)
        refresh_files()

    def pick_files():
        ps = filedialog.askopenfilenames(title='Выберите сканы', initialdir=st.get('last_dir') or None,
                                         filetypes=[('Сканы', '*.png *.tif *.tiff *.jpg *.jpeg *.bmp'), ('Все файлы', '*.*')])
        if ps:
            st['last_dir'] = os.path.dirname(ps[0]); add_files(ps)

    def pick_folder():
        d = filedialog.askdirectory(title='Папка со сканами', initialdir=st.get('last_dir') or None)
        if d:
            st['last_dir'] = d; add_files([d])

    def clear_files():
        del files[:]; refresh_files()

    ttk.Button(fb, text='Добавить…', command=pick_files).pack(side='left')
    ttk.Button(fb, text='Папка…', command=pick_folder).pack(side='left', padx=4)
    ttk.Button(fb, text='Очистить', command=clear_files).pack(side='left')

    card2 = ttk.LabelFrame(tab_work, text=' 2. Режим распознавания ', style='Card.TLabelframe'); card2.pack(fill='x', pady=(10, 0))
    ttk.Combobox(card2, textvariable=mode_var, values=[label for _v, label in MODES],
                 state='readonly').pack(fill='x')

    card3 = ttk.LabelFrame(tab_work, text=' 3. Куда сохранить ', style='Card.TLabelframe'); card3.pack(fill='x', pady=(10, 0))
    out_row = ttk.Frame(card3); out_row.pack(fill='x')
    ttk.Button(out_row, text='Выбрать…', command=lambda: pick_out()).pack(side='right')
    ttk.Label(out_row, textvariable=out_var, foreground='#555').pack(side='left', fill='x', expand=True, padx=(0, 6))

    def pick_out():
        d = filedialog.askdirectory(title='Папка для результата')
        if d: state['outdir'] = d; refresh_out()

    refresh_out()

    card4 = ttk.LabelFrame(tab_work, text=' 4. Запуск ', style='Card.TLabelframe'); card4.pack(fill='x', pady=(10, 0))
    run_btn = ttk.Button(card4, text='Преобразовать в DXF', style='Primary.TButton')
    run_btn.pack(fill='x')
    prog = ttk.Progressbar(card4, mode='indeterminate'); prog.pack(fill='x', pady=(6, 4))
    ttk.Label(card4, textvariable=status_var, foreground='#333').pack(anchor='w')
    badge = ttk.Label(tab_work, textvariable=badge_var, foreground='#777', font=('', 9)); badge.pack(anchor='w', pady=(10, 0))

    # --- вкладка «Настройки»: технические параметры
    card_cal = ttk.LabelFrame(tab_settings, text=' Калибровка сканера (X/Y) ', style='Primary.TLabelframe'); card_cal.pack(fill='x')
    cal_lbl = ttk.Label(card_cal, textvariable=cal_var, wraplength=330); cal_lbl.pack(anchor='w')
    ttk.Label(card_cal, wraplength=330, foreground='#777', justify='left',
              text='Сначала измерьте 1-ю деталь по X/Y либо пропустите — тогда сработают перекрестия или DPI.').pack(anchor='w', pady=(2, 4))
    calb = ttk.Frame(card_cal); calb.pack(fill='x')

    def refresh_cal():
        text, ok = format_calibration_status(st.get('scanner_sx', 1.0), st.get('scanner_sy', 1.0))
        cal_var.set(text)
        cal_lbl.configure(foreground='#1b5e20' if ok else '#666', font=('', 10, 'bold') if ok else ('', 10))
        if ok:
            badge_var.set('Точная калибровка X/Y активна: X=%.4f  Y=%.4f'
                          % (st.get('scanner_sx', 1.0), st.get('scanner_sy', 1.0)))
            badge.configure(foreground='#1b5e20')
        else:
            badge_var.set('Сканер: стандартный (уточнить X/Y можно после 1-го скана)')
            badge.configure(foreground='#777')

    def on_calibration_saved(sx, sy):
        st['scanner_sx'] = sx; st['scanner_sy'] = sy
        refresh_cal()

    def reset_cal():
        st['scanner_sx'] = 1.0; st['scanner_sy'] = 1.0
        save_settings(st); refresh_cal()

    def open_cal_dialog():
        import scan2dxf_fix as FX
        win = tk.Toplevel(root)
        win.title('Калибровка сканера X/Y'); win.transient(root); win.resizable(False, False)
        frm = ttk.Frame(win, padding=12); frm.pack(fill='both', expand=True)
        ttk.Label(frm, wraplength=440, justify='left', foreground='#333', text=(
            'Отсканируйте деталь и преобразуйте её. Затем измерьте штангенциркулем один горизонтальный (X) '
            'и один вертикальный (Y) размер: на готовом DXF и на самой детали. Программа посчитает поправки '
            'сканера; они применятся к следующим сканам.')).pack(anchor='w')
        rot = int(state.get('last_rot_deg', 0))
        if rot != 0:
            ttk.Label(frm, text='Поворот последнего скана: %d°' % rot, foreground='#555').pack(anchor='w', pady=(4, 8))
        fields = [('dxf_x', 'Ширина на чертеже DXF (мм):'), ('real_x', 'Реальная ширина детали (мм):'),
                  ('dxf_y', 'Высота на чертеже DXF (мм):'), ('real_y', 'Реальная высота детали (мм):')]
        vars_ = {}
        for key, title in fields:
            row = ttk.Frame(frm); row.pack(fill='x', pady=1)
            ttk.Label(row, text=title).pack(side='left')
            vars_[key] = tk.StringVar()
            ttk.Entry(row, textvariable=vars_[key], width=12).pack(side='right')

        def apply_cal():
            vals = {k: parse_mm(v.get()) for k, v in vars_.items()}
            if any(v is None for v in vals.values()):
                messagebox.showerror('Калибровка сканера', 'Введите все четыре размера числами в миллиметрах, например 100 или 99,5.', parent=win); return
            try:
                old_sx, old_sy = st.get('scanner_sx', 1.0), st.get('scanner_sy', 1.0)
                sx, sy = FX.compute_scanner_scales(vals['dxf_x'], vals['real_x'], vals['dxf_y'], vals['real_y'],
                                                   cur_sx=old_sx, cur_sy=old_sy,
                                                   rot_deg=state.get('last_rot_deg', 0))
            except FX.FixError as e:
                messagebox.showerror('Калибровка сканера', str(e), parent=win); return
            st['scanner_sx'] = sx; st['scanner_sy'] = sy
            save_settings(st); refresh_cal()
            fx = sx / old_sx if old_sx else 1.0
            fy = sy / old_sy if old_sy else 1.0
            messagebox.showinfo('Калибровка сканера', format_calibration_result(sx, sy, fx, fy), parent=win)
            win.destroy()

        cb = ttk.Frame(frm); cb.pack(fill='x', pady=(10, 0))
        ttk.Button(cb, text='Применить', command=apply_cal).pack(side='right')
        ttk.Button(cb, text='Отмена', command=win.destroy).pack(side='right', padx=(0, 6))
        fit_window_geometry(win, preferred_w=520)
        win.wait_visibility(); win.grab_set()

    ttk.Button(calb, text='Калибровка X/Y…', command=open_cal_dialog).pack(side='left')
    ttk.Button(calb, text='Сброс', command=reset_cal).pack(side='left', padx=4)

    card_scale = ttk.LabelFrame(tab_settings, text=' Масштаб по умолчанию ', style='Card.TLabelframe'); card_scale.pack(fill='x', pady=(10, 0))
    scale_row = ttk.Frame(card_scale); scale_row.pack(fill='x')
    ttk.Label(scale_row, text='Расстояние между перекрестиями (мм):').pack(side='left')
    ttk.Entry(scale_row, textvariable=ruler_var, width=8).pack(side='left', padx=(6, 0))

    dpi_fb_var = tk.BooleanVar(value=bool(st.get('allow_dpi_fallback', True)))
    dpi_mode_var = tk.StringVar(value=FALLBACK_DPI_LABELS.get(st.get('fallback_dpi_mode', 'auto'), 'Авто'))
    dpi_row = ttk.Frame(card_scale); dpi_row.pack(fill='x', pady=(4, 2))
    ttk.Checkbutton(dpi_row, text='Без перекрестий — масштаб по DPI', variable=dpi_fb_var).pack(anchor='w')
    ttk.Combobox(dpi_row, textvariable=dpi_mode_var, values=('Авто', '600', '300', '1200'), width=6,
                 state='readonly').pack(anchor='w', pady=(2, 0))

    def save_dpi_fallback(*_):
        st['allow_dpi_fallback'] = bool(dpi_fb_var.get())
        st['fallback_dpi_mode'] = FALLBACK_DPI_VALUES.get(dpi_mode_var.get(), 'auto')
        save_settings(st)

    dpi_fb_var.trace_add('write', save_dpi_fallback)
    dpi_mode_var.trace_add('write', save_dpi_fallback)

    def show_tips():
        win = tk.Toplevel(root)
        win.title('Подсказка'); win.transient(root); win.resizable(False, False)
        frm = ttk.Frame(win, padding=12); frm.pack(fill='both', expand=True)
        ttk.Label(frm, justify='left', text='Советы:\n'
                  '• скан 600 dpi, PNG или TIFF;\n'
                  '• автоулучшения в драйвере сканера выключены;\n'
                  '• детали без шаблона кладите на чёрную матовую бумагу.').pack(anchor='w')
        btns = ttk.Frame(frm); btns.pack(fill='x', pady=(10, 0))
        ttk.Button(btns, text='OK', command=win.destroy).pack(side='right')
        fit_window_geometry(win, preferred_w=440)
        win.bind('<Return>', lambda e: win.destroy()); win.bind('<Escape>', lambda e: win.destroy())
        win.wait_visibility(); win.grab_set()

    card_help = ttk.LabelFrame(tab_settings, text=' Справка ', style='Card.TLabelframe'); card_help.pack(fill='x', pady=(10, 0))
    ttk.Button(card_help, text='? Подсказка', command=show_tips).pack(anchor='w')

    refresh_cal()

    # --- результаты
    ttk.Label(right, text='Результат', font=('', 11, 'bold')).pack(anchor='w')
    rl = tk.Listbox(right, height=3, activestyle='none', exportselection=False); rl.pack(fill='x', pady=(2, 6))
    info = tk.Text(right, height=5, wrap='word', state='disabled', relief='flat', background='#f4f4f4'); info.pack(fill='x')
    pv = ttk.Label(right, text='Здесь будет изображение: красная линия на скане.', anchor='center')
    pv.pack(fill='both', expand=True, pady=(6, 6))
    rb = ttk.Frame(right); rb.pack(fill='x')
    btn_fix = ttk.Button(rb, text='Редактор контура и масштаба…', style='Primary.TButton')
    btn_dxf = ttk.Button(rb, text='Открыть DXF'); btn_dir = ttk.Button(rb, text='Открыть папку')
    btn_fix.pack(side='left', padx=(0, 6))
    for b in (btn_dxf, btn_dir): b.pack(side='left', padx=(0, 6))

    def set_info(text):
        info.configure(state='normal'); info.delete('1.0', 'end'); info.insert('1.0', text); info.configure(state='disabled')

    def current():
        sel = rl.curselection()
        return results[sel[0]] if sel else None

    def show(_=None):
        r = current()
        if r is None: return
        lines = [LEVEL_TITLE[r['level']] + '. ' + r['head']] + ['• ' + d for d in r['details']]
        set_info('\n'.join(lines))
        state['photo'] = None
        if r['overlay']:
            try:
                b64 = preview_png_b64(r['overlay'])
                if b64:
                    state['photo'] = tk.PhotoImage(data=b64); pv.configure(image=state['photo'], text='')
            except Exception:
                pv.configure(image='', text='Не удалось показать изображение.')
        else:
            pv.configure(image='', text='Изображение отсутствует.')

    rl.bind('<<ListboxSelect>>', show)
    btn_dxf.configure(command=lambda: current() and current()['dxf'] and open_path(current()['dxf']))
    btn_dir.configure(command=lambda: current() and open_path(current()['outdir']))

    def edit_current():
        r = current()
        if r is None: return
        if not r.get('dxf') or not r.get('s2d'):
            messagebox.showinfo('Скан → DXF', 'Для этого результата нет данных для правки. Преобразуйте скан заново.'); return
        open_editor(root, r, on_calibration_saved=on_calibration_saved)

    btn_fix.configure(command=edit_current)

    # --- запуск
    def worker(q, jobs, ruler, mode):
        used = set()
        try:
            for i, p in enumerate(jobs):
                q.put(('start', i, p))
                od = state['outdir'] or default_outdir(p)
                nm = safe_name(p); k = 2
                while (od, nm) in used:            # scan.png и scan.tif в одной папке не должны затирать друг друга
                    nm = '%s_%d' % (safe_name(p), k); k += 1
                used.add((od, nm))
                try:
                    r = process_one(p, ruler, od, mode, nm)
                except Exception:
                    r = dict(file=p, name=nm, outdir=od, dxf=None, overlay=None, level=RED, head=LEVEL_TITLE[RED],
                             details=['Неожиданная ошибка при обработке этого файла.\n' + traceback.format_exc()[-400:]])
                q.put(('done', i, r))
        finally:
            q.put(('end', 0, None))

    def poll():
        q = state['q']
        try:
            while True:
                kind, i, payload = q.get_nowait()
                if kind == 'start':
                    status_var.set('Обрабатываю %d из %d: %s' % (i + 1, state['n'], os.path.basename(payload)))
                elif kind == 'done':
                    results.append(payload)
                    state['last_rot_deg'] = int(payload.get('rot_deg') or 0)
                    rl.insert('end', '%s  —  %s' % (payload['name'], LEVEL_TITLE[payload['level']]))
                    rl.itemconfig('end', background=LEVEL_BG[payload['level']])
                    rl.selection_clear(0, 'end'); rl.selection_set('end'); show()
                elif kind == 'end':
                    prog.stop(); state['busy'] = False; run_btn.configure(state='normal')
                    status_var.set('Готово. Выберите файл в списке, чтобы посмотреть результат.')
                    return
        except queue.Empty:
            pass
        root.after(200, poll)

    def start():
        if state['busy']: return
        if not files:
            messagebox.showinfo('Скан → DXF', 'Сначала добавьте хотя бы один скан.'); return
        ruler = parse_ruler(ruler_var.get())
        if ruler is None:
            messagebox.showwarning('Скан → DXF', 'Расстояние между перекрестиями должно быть числом в миллиметрах, например 100 или 99.9.'); return
        st.update(ruler_mm=ruler_var.get().strip(), mode=MODE_VALUES.get(mode_var.get(), 'auto'), outdir=state['outdir'],
                  allow_dpi_fallback=bool(dpi_fb_var.get()),
                  fallback_dpi_mode=FALLBACK_DPI_VALUES.get(dpi_mode_var.get(), 'auto'))
        save_settings(st)
        del results[:]; rl.delete(0, 'end'); set_info('')
        state['busy'] = True; state['q'] = queue.Queue(); state['n'] = len(files)
        run_btn.configure(state='disabled'); prog.start(12)
        threading.Thread(target=worker, args=(state['q'], list(files), ruler, MODE_VALUES.get(mode_var.get(), 'auto')),
                         daemon=True).start()
        root.after(200, poll)

    run_btn.configure(command=start)

    def on_close():
        if state['busy'] and not messagebox.askyesno('Скан → DXF', 'Идёт обработка. Закрыть окно и прервать её?'): return
        root.destroy()
        os._exit(0) if state['busy'] else None

    root.protocol('WM_DELETE_WINDOW', on_close)
    if initial_files: add_files(initial_files)
    fit_window_geometry(root, preferred_w=1040, preferred_h=700)
    if start_mainloop:
        root.mainloop()
    return root


# ----------------------------------------------------------------------------------------------------------------
# окно правки контура
# ----------------------------------------------------------------------------------------------------------------
def open_editor(master, result, on_calibration_saved=None):
    import tkinter as tk
    from tkinter import ttk, messagebox, simpledialog
    import cv2
    import numpy as np
    import scan2dxf_fix as FX

    try:
        fx = FX.Fixer(result['dxf'], result['s2d'])
    except Exception as e:
        messagebox.showerror('Правка контура', 'Не удалось открыть данные для правки: %s' % e); return
    base = os.path.splitext(result['dxf'])[0]
    out_dxf = base + '_правка.dxf'; out_json = base + '_правки.json'
    saved_ops = []
    try:
        with open(out_json, encoding='utf-8') as f: saved_ops = json.load(f).get('ops', [])
    except Exception:
        pass
    if saved_ops and messagebox.askyesno('Правка контура', 'Найдены сохранённые правки (%d шт.). Применить их к этому чертежу?' % len(saved_ops)):
        ok, bad = fx.replay(saved_ops)
        if bad: messagebox.showinfo('Правка контура', 'Применено %d, не удалось применить %d (контур отличается от прошлого раза).' % (ok, bad))

    win = tk.Toplevel(master); win.title('Правка контура: ' + result['name'])
    st = dict(flags=[], cur=None, cx=0.0, cy=0.0, z=2.0, w=900, h=640, pending=None, photo=None, moved=False, press=None, drag=None,
              dirty=bool(saved_ops and fx.ops), job=None, pv=None, await_face=None, measure=False, mm_marks=[], calib=None,
              ruler=None, ruler_line=None, hover=None, sym_axis=None)
    MODES = {'Автоматически': 'auto', 'Прямая': 'line', 'Угол': 'corner', 'Дуга или кривая': 'arc',
             'Симметрия (половина)': 'symmetry', 'Окно / паз (размер)': 'hole', 'Линейка (замер)': 'ruler'}
    mode_var = tk.StringVar(value='Автоматически'); two_var = tk.BooleanVar(value=False); now_var = tk.BooleanVar(value=False)
    show_bg = tk.BooleanVar(value=True)
    msg = tk.StringVar(value=''); flag_var = tk.StringVar(value=''); dims_var = tk.StringVar(value=FX.format_part_dims(None))

    bar = ttk.Frame(win, padding=(6, 6, 6, 2)); bar.pack(fill='x')
    g1 = ttk.LabelFrame(bar, text=' Исправить: кликните по месту на контуре ', padding=6); g1.pack(fill='x')
    row2 = ttk.Frame(bar); row2.pack(fill='x', pady=(4, 0))
    r1 = ttk.Frame(g1); r1.pack(fill='x')
    ttk.Label(r1, text='Что исправлять:').pack(side='left')
    cb = ttk.Combobox(r1, textvariable=mode_var, values=list(MODES), state='readonly', width=20); cb.pack(side='left', padx=(4, 10))
    cb.bind('<<ComboboxSelected>>', lambda e: recompute())
    ttk.Checkbutton(r1, text='Участок двумя кликами', variable=two_var, command=lambda: reset_pending()).pack(side='left', padx=2)
    ttk.Checkbutton(r1, text='Применять сразу', variable=now_var).pack(side='left', padx=6)
    r2 = ttk.Frame(g1); r2.pack(fill='x', pady=(4, 0))
    ttk.Button(r2, text='Применить  (Enter)', command=lambda: apply_preview()).pack(side='left')
    ttk.Button(r2, text='Отмена  (Esc)', command=lambda: cancel()).pack(side='left', padx=4)
    ttk.Button(r2, text='Отменить правку  (Z)', command=lambda: do_undo()).pack(side='left', padx=(10, 0))
    g2 = ttk.LabelFrame(row2, text=' Участки для проверки ', padding=6); g2.pack(side='left', padx=(0, 8))
    ttk.Button(g2, text='Следующий участок  (N)', command=lambda: next_flag()).pack(anchor='w')
    ttk.Label(g2, textvariable=flag_var, foreground='#555').pack(anchor='w', pady=(4, 0))
    g3 = ttk.LabelFrame(row2, text=' Файл и проверка ', padding=6); g3.pack(side='left')
    g3.columnconfigure(0, weight=1); g3.columnconfigure(1, weight=1)
    ttk.Button(g3, text='Калибровка X/Y', command=lambda: start_calibration()).grid(row=0, column=0, sticky='ew', padx=(0, 4), pady=(0, 4))
    ttk.Button(g3, text='Сохранить  (Ctrl+S)', command=lambda: do_save()).grid(row=0, column=1, sticky='ew', pady=(0, 4))
    ttk.Button(g3, text='Показать всё  (F)', command=lambda: fit_view()).grid(row=1, column=0, sticky='ew', padx=(0, 4))
    ttk.Checkbutton(g3, text='Подложка  (B)', variable=show_bg, command=lambda: redraw()).grid(row=1, column=1, sticky='w')
    hint = ttk.Label(win, textvariable=msg, padding=(10, 6), wraplength=980, font=('', 11)); hint.pack(fill='x')

    def fit_hint(ev):
        hint.configure(wraplength=max(320, int(ev.width) - 40))

    win.bind('<Configure>', fit_hint)
    cv = tk.Canvas(win, background='#ccc', highlightthickness=0); cv.pack(fill='both', expand=True)
    status = ttk.Frame(win, padding=(8, 2)); status.pack(fill='x')
    dims_label = ttk.Label(status, textvariable=dims_var, foreground='#0d47a1', font=('', 10, 'bold'), anchor='e', justify='right')
    dims_label.pack(side='right', padx=(8, 8))
    status_hint = ttk.Label(status, foreground='#666', wraplength=560,
                            text='Колесо: масштаб · Перетаскивание: сдвиг · Красный: итог · Жёлтые: проверить')
    status_hint.pack(side='left', fill='x', expand=True)

    def fit_status(ev):
        status_hint.configure(wraplength=max(240, int(ev.width) - dims_label.winfo_reqwidth() - 32))

    status.bind('<Configure>', fit_status)

    def say(text, bad=False):
        msg.set(text); hint.configure(foreground='#b00020' if bad else '#1b5e20')

    HELLO = ('Кликните по месту на красном контуре, которое нужно исправить: по прямому краю, по углу или по дуге. '
             'Программа сама поймёт, что это, и покажет зелёным, что получится. Enter применит, Esc отменит.')

    def refresh_flags():
        try: st['flags'] = fx.suspects()
        except Exception: st['flags'] = []
        st['cur'] = None; flag_var.set('Участков для проверки: %d' % len(st['flags']) if st['flags'] else 'Участков для проверки нет')

    def clear_preview():
        st['pv'] = None
        fx.clear_preview()

    def reset_pending():
        st['pending'] = None; clear_preview(); st['await_face'] = None; st['sym_axis'] = None; redraw()

    def mode_now(): return MODES.get(mode_var.get(), 'auto')

    def show_symmetry_preview(p, axis=None):
        """показать отражение половины детали; ничего не меняет в чертеже"""
        try:
            res = fx.fix_symmetry(p, axis=axis, preview=True)
        except FX.SharedLine as e:
            st['await_face'] = (p, None); clear_preview(); say(str(e), True); return False
        except FX.FixError as e:
            clear_preview(); say(str(e), True); return False
        so, sn = fx.diff_segments(res['old'], res['new'])
        st['pv'] = dict(p1=p, p2=None, kind='symmetry', segs=dict(old=so, new=sn), text=res['text'], axis=res['axis'])
        say('Симметрия (половина): %s  Enter — применить. Esc или клик в другое место — отменить.' % res['text'])
        return True

    def show_preview(p1, p2=None):
        """посчитать и показать, что получится; ничего не меняет в чертеже"""
        if mode_now() == 'symmetry':
            return show_symmetry_preview(p1)
        try:
            kind, text, k, old, new = fx.preview(p1, p2, mode_now())
        except FX.SharedLine as e:
            st['await_face'] = (p1, p2); clear_preview(); say(str(e), True); return False
        except FX.FixError as e:
            clear_preview(); say(str(e), True); return False
        so, sn = fx.diff_segments(old, new)
        st['pv'] = dict(p1=p1, p2=p2, kind=kind, segs=dict(old=so, new=sn), text=text)
        names = {'line': 'Прямая по краю', 'corner': 'Угол', 'arc': 'Дуга'}
        say('%s: %s  Enter — применить. Esc или клик в другое место — отменить. Если программа определила неверно, выберите «Что исправлять» вручную.' % (names.get(kind, kind), text))
        return True

    def recompute():
        """после смены «Что исправлять» пересчитать предпросмотр для того же места"""
        if mode_now() == 'ruler':
            st['pending'] = None; clear_preview(); st['ruler'] = None; st['ruler_line'] = None
            say('Линейка: кликните две точки на чертеже, чтобы измерить расстояние. Чертёж не меняется.')
            redraw()
        elif mode_now() == 'hole':
            st['ruler'] = None; st['ruler_line'] = None; st['pending'] = None; clear_preview()
            say('Окно / паз: кликните внутри или по стенке синего окна (HOLES), чтобы задать точные размеры.')
            redraw()
        else:
            st['ruler'] = None; st['ruler_line'] = None
            pv = st['pv']
            if pv is not None:
                if mode_now() == 'symmetry':
                    show_symmetry_preview(pv['p1'], pv.get('axis') if pv.get('kind') == 'symmetry' else None)
                else:
                    show_preview(pv['p1'], pv['p2'])
                redraw()
        try: win.focus_set()
        except Exception: pass

    def apply_preview():
        pv = st['pv']
        if pv is None: say('Сначала кликните по месту, которое нужно исправить.', True); return
        try:
            if pv.get('kind') == 'symmetry':
                kind, text = 'symmetry', fx.fix_symmetry(pv['p1'], axis=pv.get('axis'))
            else:
                kind, text = fx.fix_auto(pv['p1'], pv['p2'], mode_now())
        except FX.FixError as e:
            clear_preview(); say(str(e), True); redraw(); return
        clear_preview(); st['dirty'] = True; refresh_flags(); say('Готово. %s Для отмены нажмите Z.' % text); redraw(); refresh_dims()

    def cancel():
        if st['measure']: st['measure'] = False; st['mm_marks'] = []
        st['calib'] = None; st['ruler'] = None; st['ruler_line'] = None
        st['pending'] = None; clear_preview(); st['await_face'] = None; st['sym_axis'] = None; say(HELLO); redraw()

    def next_flag():
        if not st['flags']: say('Программа не нашла участков, где контур заметно расходится со сканом.'); return
        st['cur'] = 0 if st['cur'] is None else (st['cur'] + 1) % len(st['flags']); r = st['flags'][st['cur']]
        st['cx'], st['cy'] = r['pos']; st['z'] = max(st['z'], 22.0); st['pending'] = None; st['measure'] = False
        shown = show_preview(np.array(r['pos'], float))
        head = 'Участок %d из %d. %s ' % (st['cur'] + 1, len(st['flags']), r['text'])
        if shown: say(head + 'Предлагаю исправление (зелёным). Enter: принять. N: пропустить и перейти к следующему.')
        else: say(head + 'Если это действительно ошибка, кликните рядом и посмотрите, что предложит программа.', False)
        redraw()

    def canvas_size():
        w = cv.winfo_width() if isinstance(cv.winfo_width(), int) else 0; h = cv.winfo_height() if isinstance(cv.winfo_height(), int) else 0
        st['w'] = w if w > 50 else 900; st['h'] = h if h > 50 else 640

    def fit_view():
        canvas_size(); lo, hi = fx.bounds(); st['cx'], st['cy'] = (lo + hi) / 2
        st['z'] = 0.92 * min(st['w'] / max(hi[0] - lo[0], 1), st['h'] / max(hi[1] - lo[1], 1)); redraw()

    def redraw(_=None):
        st['job'] = None; canvas_size()
        marks = ([st['pending']] if st['pending'] is not None else []) + list(st.get('mm_marks', []))
        if st['pv']: pv = st['pv']['segs']
        elif st.get('ruler_line'): pv = dict(old=[], new=[st['ruler_line']])
        else: pv = None
        im = fx.render(st['cx'], st['cy'], st['z'], st['w'], st['h'], marks, st['flags'], st['cur'], pv, show_bg=show_bg.get())
        ok, enc = cv2.imencode('.png', im)
        if not ok: return
        st['photo'] = tk.PhotoImage(data=base64.b64encode(enc.tobytes()).decode('ascii'))
        cv.delete('all'); cv.create_image(0, 0, anchor='nw', image=st['photo'])

    def toggle_bg():
        show_bg.set(not show_bg.get()); redraw()

    def refresh_dims():
        p = st.get('hover')
        dims_var.set(FX.format_part_dims(fx.inspect_at(p) if p is not None else None))

    def update_dims(ev):
        st['hover'] = to_mm(ev)
        refresh_dims()

    def later():
        if st['job'] is None: st['job'] = win.after(30, redraw)

    def parse_num(t):
        try: v = float(str(t).strip().replace(',', '.').replace('мм', '').strip())
        except ValueError: return None
        return v if 1.0 <= v <= 2000.0 else None

    def start_measure():
        st['measure'] = True; st['calib'] = None; st['pending'] = None; clear_preview(); st['mm_marks'] = []
        say('Проверка размера: кликните на двух краях, между которыми вы мерили штангенциркулем (например, на противоположных сторонах детали). Esc: выйти.'); redraw()

    def ruler_click(p):
        """Линейка: две точки, расстояние и разность по осям. Чертеж не меняется."""
        if st['ruler'] is None:
            st['ruler'] = p; st['mm_marks'] = [p]; st['ruler_line'] = None
            say('Линейка: кликните вторую точку для замера. Чертёж не меняется.')
        else:
            a, st['ruler'] = st['ruler'], None
            dx, dy = p[0] - a[0], p[1] - a[1]
            st['ruler_line'] = (a, p); st['mm_marks'] = [a, p]
            say('Замер: %.2f мм (ΔX=%.2f, ΔY=%.2f)' % (math.hypot(dx, dy), abs(dx), abs(dy)))
        redraw()

    def edit_hole(p, info):
        """Окно размеров паза: точные ширина/высота и сдвиг центра. Чертёж меняется только по «Применить»."""
        dlg = tk.Toplevel(win); dlg.title('Окно / паз: точные размеры'); dlg.transient(win); dlg.resizable(False, False)
        frm = ttk.Frame(dlg, padding=12); frm.pack(fill='both', expand=True)
        ttk.Label(frm, text='Текущее окно: %.2f × %.2f мм' % (info['obb_w'], info['obb_h']),
                  font=('', 11, 'bold')).grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 8))
        fields = [('Ширина (мм)', '%.2f' % info['obb_w']), ('Высота (мм)', '%.2f' % info['obb_h']),
                  ('Сдвиг X (мм)', '0'), ('Сдвиг Y (мм)', '0')]
        vars_ = []; first = None
        for i, (label, value) in enumerate(fields, start=1):
            ttk.Label(frm, text=label).grid(row=i, column=0, sticky='w', padx=(0, 10), pady=2)
            v = tk.StringVar(value=value); vars_.append(v)
            entry = ttk.Entry(frm, textvariable=v, width=12); entry.grid(row=i, column=1, sticky='ew', pady=2)
            if first is None: first = entry
        ttk.Label(frm, text='Введите точные размеры (например, 20,0 × 3,5 под паз фанеры). Отмена правки — клавиша Z.',
                  foreground='#555', wraplength=330, justify='left').grid(row=5, column=0, columnspan=2, sticky='w', pady=(8, 10))
        btns = ttk.Frame(frm); btns.grid(row=6, column=0, columnspan=2, sticky='e')

        def apply_hole():
            vals = [parse_mm(v.get()) for v in vars_]
            if any(v is None for v in vals):
                messagebox.showerror('Окно / паз', 'Введите числа в миллиметрах, например 20,0 и 3,5.', parent=dlg); return
            w, h, ddx, ddy = vals
            try: text = fx.fix_hole(p, w, h, dx=ddx, dy=ddy)
            except FX.FixError as e:
                messagebox.showerror('Окно / паз', str(e), parent=dlg); return
            dlg.destroy()
            st['dirty'] = True; refresh_dims(); redraw()
            say('Готово. %s Для отмены нажмите Z.' % text)

        ttk.Button(btns, text='Применить', command=apply_hole).pack(side='left', padx=(0, 6))
        ttk.Button(btns, text='Отмена', command=dlg.destroy).pack(side='left')
        dlg.bind('<Return>', lambda e: apply_hole()); dlg.bind('<Escape>', lambda e: dlg.destroy())
        fit_window_geometry(dlg, preferred_w=400)
        dlg.wait_visibility(); dlg.grab_set(); first.focus_set()

    def hole_click(p):
        info = fx.hole_at(p)
        if info is None:
            say('Кликните внутри или по стенке синего окна (HOLES)')
            return
        edit_hole(p, info)

    def do_measure(a, b):
        st['measure'] = False
        d, pa, pb, how = fx.measure(a, b); st['mm_marks'] = [pa, pb]; redraw()
        t = simpledialog.askstring('Проверка размера', 'По чертежу: %.2f мм (%s).\nСколько показал штангенциркуль, мм?' % (d, how), parent=win)
        if not t: say('По чертежу %.2f мм. Измерение не завершено.' % d); return
        val = parse_num(t)
        if val is None: say('Введите размер в миллиметрах, например 57.5.', True); return
        f = val / d; diff = val - d
        if abs(diff) < 0.05 and abs(f - 1) < 0.0005:
            say('Чертёж %.2f мм, штангенциркуль %.2f мм: совпадает.' % (d, val)); return
        note = 'Расхождение %+.2f мм (%+.2f%%). ' % (diff, (f - 1) * 100)
        r0 = result.get('ruler')
        if r0: note += 'Если у других деталей такое же расхождение, то расстояние между перекрестиями на самом деле около %.2f мм, а не %.2f: впишите его в основном окне и преобразуйте скан заново. ' % (r0 * f, r0)
        if abs(f - 1) > 0.1: say(note + 'Это слишком много: проверьте, что вы измеряли тот же размер.', True); return
        if messagebox.askyesno('Проверка размера', note + '\n\nПодогнать масштаб всего чертежа на %+.2f%%?' % ((f - 1) * 100)):
            fx.scale(f); st['dirty'] = True; refresh_flags(); st['mm_marks'] = []; say('Масштаб подогнан: теперь этот размер %.2f мм (с точностью шага сетки 0.05 мм).' % val); refresh_dims()
        else:
            say(note)

    def ask_real_mm(text):
        while True:
            t = simpledialog.askstring('Калибровка X/Y', text, parent=win)
            if t is None: return None          # Cancel: выходим молча, без окна ошибки
            v = parse_mm(t)
            if v is not None and v > 0: return v
            messagebox.showerror('Калибровка X/Y', 'Введите размер в миллиметрах положительным числом, например 148,5.', parent=win)

    def start_calibration():
        st['measure'] = False; st['mm_marks'] = []
        st['pending'] = None; clear_preview(); st['await_face'] = None; st['ruler'] = None; st['ruler_line'] = None
        st['calib'] = dict(step='x', p1=None, seg_x=None)
        say('Калибровка X/Y (1/2): кликните 2 точки ширины (по X)'); redraw()

    def do_calibration_click(p):
        c = st['calib']
        if c['p1'] is None:
            c['p1'] = p; st['pending'] = p
            say('Калибровка X/Y (%s): теперь кликните вторую точку.' % ('1/2' if c['step'] == 'x' else '2/2')); redraw(); return
        a, c['p1'] = c['p1'], None; st['pending'] = None
        if c['step'] == 'x':
            d = abs(p[0] - a[0])
            real = ask_real_mm('По чертежу ширина (X): %.2f мм.\nСколько показал штангенциркуль, мм?' % d)
            if real is None: st['calib'] = None; say('Калибровка отменена.'); redraw(); return
            c['seg_x'] = (a, p, real); c['step'] = 'y'
            say('Калибровка X/Y (2/2): кликните 2 точки высоты (по Y)'); redraw(); return
        d = abs(p[1] - a[1])
        real = ask_real_mm('По чертежу высота (Y): %.2f мм.\nСколько показал штангенциркуль, мм?' % d)
        if real is None: st['calib'] = None; say('Калибровка отменена.'); redraw(); return
        st['calib'] = None
        p1x, p2x, rx = c['seg_x']; p1y, p2y, ry = a, p, real
        prof = load_settings()
        try:
            fxv, fyv, nsx, nsy = calibrate_from_segments(
                p1x, p2x, rx, p1y, p2y, ry, cur_sx=prof.get('scanner_sx', 1.0), cur_sy=prof.get('scanner_sy', 1.0),
                rot_deg=int(result.get('rot_deg') or 0))
            fx.scale(fxv, fyv)
        except FX.FixError as e:
            messagebox.showerror('Калибровка X/Y', str(e), parent=win); say(str(e), True); redraw(); return
        st['dirty'] = True; clear_preview(); refresh_flags()
        say('Калибровка применена: X×%.4f, Y×%.4f. Сохраните чертёж (Ctrl+S).' % (fxv, fyv)); redraw(); refresh_dims()
        if messagebox.askyesno('Калибровка X/Y', 'Применить X=%.4f  Y=%.4f ко всем следующим сканам?' % (nsx, nsy), parent=win):
            prof['scanner_sx'] = nsx; prof['scanner_sy'] = nsy
            save_settings(prof)
            if on_calibration_saved: on_calibration_saved(nsx, nsy)
            say(format_calibration_result(nsx, nsy, fxv, fyv, in_editor=True))

    def to_mm(ev): return fx.view_to_mm(ev.x, ev.y, st['cx'], st['cy'], st['z'], st['w'], st['h'])

    def on_wheel(ev):
        d = getattr(ev, 'delta', 0) or (120 if getattr(ev, 'num', 0) == 4 else -120)
        f = 1.25 if d > 0 else 0.8; p = to_mm(ev); nz = min(max(st['z'] * f, 0.5), 400.0)
        # точка под курсором остаётся на месте
        st['cx'] = p[0] - (ev.x - st['w'] / 2) / nz; st['cy'] = p[1] + (ev.y - st['h'] / 2) / nz; st['z'] = nz; later()

    def on_press(ev):
        st['press'] = (ev.x, ev.y); st['drag'] = (ev.x, ev.y, st['cx'], st['cy']); st['moved'] = False
        try: cv.focus_set()
        except Exception: pass

    def on_motion(ev):
        if st['drag'] is None:
            update_dims(ev); return
        x0, y0, cx0, cy0 = st['drag']
        if abs(ev.x - x0) + abs(ev.y - y0) > 5: st['moved'] = True
        if st['moved']:
            st['cx'] = cx0 - (ev.x - x0) / st['z']; st['cy'] = cy0 + (ev.y - y0) / st['z']; later()

    def symmetry_click(p):
        """Симметрия: один клик — авто-ось; с «Участок двумя кликами» — 2 клика ось, 3-й сторона для сохранения."""
        if two_var.get():
            if st.get('sym_axis') is not None:
                axis, st['sym_axis'] = st['sym_axis'], None
                st['pending'] = None
                if show_symmetry_preview(p, axis) and now_var.get(): apply_preview()
                return
            if st['pending'] is None:
                st['pending'] = p; st['sym_axis'] = None; clear_preview(); st['mm_marks'] = [p]
                say('Симметрия: кликните вторую точку оси симметрии.')
                return
            a, st['pending'] = st['pending'], None
            d = np.asarray(p, float) - np.asarray(a, float); L = float(np.hypot(*d))
            if L < 1.0:
                say('Ось симметрии слишком короткая: кликните две точки подальше друг от друга.', True); return
            st['sym_axis'] = (np.asarray(a, float).copy(), d / L); st['mm_marks'] = [a, p]
            say('Ось симметрии задана. Кликните половину, которую оставить: её отразят на другую сторону.')
            return
        if show_symmetry_preview(p) and now_var.get(): apply_preview()

    def on_release(ev):
        st['drag'] = None
        p = to_mm(ev); st['hover'] = p
        if st['moved']: refresh_dims(); return
        try:
            if st['calib'] is not None: do_calibration_click(p)
            elif st['measure']:
                if st['pending'] is None: st['pending'] = p; st['mm_marks'] = []; say('Теперь кликните на втором крае.')
                else: a, st['pending'] = st['pending'], None; do_measure(a, p)
            elif mode_now() == 'ruler': ruler_click(p)
            elif mode_now() == 'symmetry': symmetry_click(p)
            elif mode_now() == 'hole': hole_click(p)
            elif st['await_face'] is not None:
                p1, p2 = st['await_face']; k = fx.select_face_at(p)
                if k is None: say('Кликните внутри контура нужной детали.', True)
                else:
                    st['await_face'] = None
                    if show_preview(p1, p2) and now_var.get(): apply_preview()
            elif two_var.get():
                if st['pending'] is None: st['pending'] = p; clear_preview(); say('Теперь кликните в конце участка.')
                else:
                    a, st['pending'] = st['pending'], None
                    if show_preview(a, p) and now_var.get(): apply_preview()
            else:
                if show_preview(p) and now_var.get(): apply_preview()
        except FX.FixError as e:
            st['pending'] = None; say(str(e), True)
        except Exception as e:
            st['pending'] = None; say('Не удалось: %s' % e, True)
        refresh_dims(); redraw()

    def do_undo():
        say('Правка отменена.' if fx.undo() else 'Отменять нечего.', False); st['pending'] = None; clear_preview(); st['dirty'] = True; refresh_flags(); redraw(); refresh_dims()

    def do_save():
        try:
            fx.save(out_dxf)
            with open(out_json, 'w', encoding='utf-8') as f: json.dump({'ops': fx.ops}, f, ensure_ascii=False, indent=1)
            st['dirty'] = False; say('Сохранено: ' + out_dxf)
        except Exception as e:
            say('Не удалось сохранить: %s' % e, True)

    def on_key(ev):
        w = getattr(ev, 'widget', None)
        if w is not None and hasattr(w, 'winfo_class') and w.winfo_class() in ('Entry', 'TEntry', 'Text', 'TCombobox'): return
        ch = (getattr(ev, 'char', '') or '').lower(); ks = getattr(ev, 'keysym', '') or ''
        if ch in ('z', 'я') or ks in ('z', 'Z', 'Cyrillic_ya', 'Cyrillic_YA'): do_undo()
        elif ch in ('n', 'т') or ks in ('n', 'N', 'Cyrillic_te', 'Cyrillic_TE'): next_flag()
        elif ch in ('f', 'а') or ks in ('f', 'F', 'Cyrillic_a', 'Cyrillic_A'): fit_view()
        elif ch in ('b', 'и') or ks in ('b', 'B', 'Cyrillic_i', 'Cyrillic_I') or getattr(ev, 'keycode', None) == 66: toggle_bg()

    def on_close():
        if st['dirty'] and messagebox.askyesnocancel('Правка контура', 'Сохранить исправленный чертёж?') is True: do_save()
        win.destroy()

    cv.bind('<MouseWheel>', on_wheel); cv.bind('<Button-4>', on_wheel); cv.bind('<Button-5>', on_wheel)
    cv.bind('<Motion>', on_motion)
    cv.bind('<ButtonPress-1>', on_press); cv.bind('<B1-Motion>', on_motion); cv.bind('<ButtonRelease-1>', on_release)
    cv.bind('<Configure>', lambda e: later())
    for seq in ('<Return>', '<KP_Enter>'): win.bind(seq, lambda e: apply_preview())
    win.bind('<Escape>', lambda e: cancel()); win.bind('<Key>', on_key)
    for seq in ('<Control-s>', '<Control-S>', '<Control-Cyrillic_yeru>', '<Control-Cyrillic_YERU>'): win.bind(seq, lambda e: do_save())
    win.protocol('WM_DELETE_WINDOW', on_close)
    refresh_flags(); say(HELLO); win.after(100, fit_view)
    fit_window_geometry(win, preferred_w=1120, preferred_h=800)
    try: win.focus_set()
    except Exception: pass
    return dict(fx=fx, st=st, win=win, hint=hint, show_bg=show_bg, dims_var=dims_var, dims_label=dims_label, mode_var=mode_var,
                handlers=dict(next_flag=next_flag, press=on_press, release=on_release, motion=on_motion, wheel=on_wheel, save=do_save, undo=do_undo, fit=fit_view,
                                            apply=apply_preview, cancel=cancel, measure=start_measure, calibration=start_calibration, mode_var=mode_var, two_var=two_var, now_var=now_var, key=on_key,
                                            toggle_bg=toggle_bg, update_dims=update_dims, ruler_click=ruler_click))


CHECK_IMPORT_MODULES = (
    'scan2dxf', 'scan2dxf_fix',
    's2d.geom', 's2d.dxf_io', 's2d.crosses_and_edge', 's2d.stage_a', 's2d.holes_tabs', 's2d.edges', 's2d.regularize',
    'numpy', 'cv2', 'scipy.interpolate', 'scipy.spatial', 'skimage.morphology', 'skimage.filters',
)


def check_imports(include_tk=True):
    """Импортировать модули программы; вернуть список проблем (пустой список — всё в порядке).

    tkinter импортируется только по запросу, чтобы сама проверка работала и без Tk.
    """
    import importlib
    names = CHECK_IMPORT_MODULES + (('tkinter',) if include_tk else ())
    problems = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            problems.append('%s: %s' % (name, exc))
    return problems


def _arg_value(argv, flag):
    """Значение, идущее сразу после флага; None, если флага нет или значение пустое."""
    if flag not in argv:
        return None
    index = argv.index(flag) + 1
    return argv[index] if index < len(argv) else None


def run_check_imports(argv):
    """Самопроверка сборки: код 0 и файл «OK» для --check-imports-out, иначе код 1."""
    problems = check_imports()
    if problems:
        print('Ошибка самопроверки:\n' + '\n'.join(problems))
        return 1
    out_path = _arg_value(argv, '--check-imports-out')
    if out_path:
        try:
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write('OK\n')
        except OSError as exc:
            print('Не удалось записать файл самопроверки %s: %s' % (out_path, exc))
            return 1
    print('OK')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--check-imports' in argv:
        return run_check_imports(argv)
    try:
        import numpy, cv2, scipy, skimage  # noqa: F401
    except ImportError as e:
        msg = 'Не установлены нужные библиотеки (%s).\nЗапустите «Установка.bat» один раз и повторите.' % e
        try:
            import tkinter as tk
            from tkinter import messagebox
            r = tk.Tk(); r.withdraw(); messagebox.showerror('Скан → DXF', msg); r.destroy()
        except Exception:
            print(msg)
        return 1
    run_gui(argv)
    return 0


if __name__ == '__main__':
    sys.exit(main())
