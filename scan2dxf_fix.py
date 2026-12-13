#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Правка контура по клику (ядро, без tkinter).

Принцип тот же, что при ручной работе в AutoCAD с XLINE: человек показывает два пункта на прямом участке настоящего края,
программа строит по реальным точкам края скана прямую и пересчитывает углы как пересечения соседних прямых.

Вход: DXF, который выдал scan2dxf.py, и файл NAME.s2d с измеренным контуром (его пишет движок рядом с DXF).
"""
import os, json, math
import numpy as np

STEP = 0.05            # сетка округления вершин, как в движке
BAND_PICK = 1.0        # мм: насколько далеко от прямой пользователя ищем точки края
BAND_REFIT = 0.30      # мм: полоса при уточнении прямой
BAND_EDGE = 6.0        # мм: насколько далеко от клика ищем контур/угол
SHARED_BAND = 0.35    # мм: детали, чей контур в пределах этого расстояния от клика, считаются «общей линией»
EDGE_SUSPECT = 0.30    # мм: ребро, смещённое от края скана больше этого, помечается
CORNER_SUSPECT = 0.45  # мм: угол, стоящий дальше ожидаемого (с учётом скругления острого угла) от края, помечается
TOUCH = 1.5            # мм: рёбра контура ближе этого к новой прямой заменяются ею
AXIS_TOL_DEG = 3.5     # как в движке: допуск выравнивания по оси (участок >= 3 мм)
AXIS_TOL_SHORT_DEG = 7.0
ARC_EDGE_MAX = 12.0       # мм: звено длиннее этого не считается куском дуги
ARC_TURN_MAX = 30.0       # градусов: излом на вершине больше этого не гладкий, это угол
ARC_RES_MAX = 0.12        # мм: допустимый разброс точек края вокруг окружности (p95)
ARC_SAG = 0.02            # мм: стрелка прогиба между вершинами ломаной, которой рисуется дуга
MAX_SHIFT = 10.0       # мм: вершина не должна уезжать дальше (защита от промаха кликом)


class FixError(Exception):
    """Понятная пользователю причина, почему правка не применилась."""


class SharedLine(FixError):
    """Клик на общей линии реза двух деталей: нужно, чтобы человек указал деталь."""


# ----------------------------------------------------------------------------------------------------------------
# DXF в формате движка
# ----------------------------------------------------------------------------------------------------------------
def read_dxf(path):
    toks = [l.strip() for l in open(path, encoding='utf-8', errors='replace').read().split('\n')]
    i0 = None
    for i in range(len(toks) - 3):
        if toks[i] == '0' and toks[i + 1] == 'SECTION' and toks[i + 2] == '2' and toks[i + 3] == 'ENTITIES': i0 = i + 4; break
    if i0 is None: raise FixError('Это не DXF, созданный программой.')
    prefix = toks[:i0]; ents = []; i = i0
    while i < len(toks) - 1:
        if toks[i] == '0' and toks[i + 1] == 'POLYLINE':
            layer = None; closed = False; i += 2
            while not (toks[i] == '0' and toks[i + 1] in ('VERTEX', 'SEQEND')):
                if toks[i] == '8': layer = toks[i + 1]
                if toks[i] == '70': closed = bool(int(toks[i + 1]) & 1)
                i += 2
            pts = []
            while toks[i] == '0' and toks[i + 1] == 'VERTEX':
                i += 2; x = y = None
                while toks[i] != '0':
                    if toks[i] == '10': x = float(toks[i + 1])
                    if toks[i] == '20': y = float(toks[i + 1])
                    i += 2
                pts.append((x, y))
            i += 2
            while toks[i] != '0': i += 2
            ents.append(dict(layer=layer, pts=np.array(pts, float), closed=closed))
        else:
            i += 2
    return prefix, ents


def write_dxf(path, prefix, ents):
    o = list(prefix)
    for e in ents:
        o += ['0', 'POLYLINE', '8', e['layer'], '66', '1', '10', '0.0', '20', '0.0', '30', '0.0', '70', '1' if e['closed'] else '0']
        for q in e['pts']: o += ['0', 'VERTEX', '8', e['layer'], '10', '%.3f' % q[0], '20', '%.3f' % q[1], '30', '0.0']
        o += ['0', 'SEQEND', '8', e['layer']]
    o += ['0', 'ENDSEC', '0', 'EOF']
    with open(path, 'w', encoding='utf-8') as f: f.write('\n'.join(o) + '\n')


# ----------------------------------------------------------------------------------------------------------------
# геометрия
# ----------------------------------------------------------------------------------------------------------------
def tls(P):
    c = P.mean(0); u, s, vt = np.linalg.svd(P - c, full_matrices=False); return c, vt[0]


def inside(pt, poly):
    x, y = pt; xs, ys = poly[:, 0], poly[:, 1]; x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (y2 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = xs + (y - ys) * (x2 - xs) / (y2 - ys)
    return bool(np.count_nonzero(cond & (x < xi)) % 2)


def _convex_hull(pts):
    """Выпуклая оболочка (монотонная цепочка) на чистом Python: без cv2 и scipy."""
    P = sorted(set((float(q[0]), float(q[1])) for q in np.asarray(pts, float)))
    if len(P) < 3: return np.array(P, float)

    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0: lo.pop()
        lo.append(q)
    for q in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0: up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1], float)


def min_area_dims(pts):
    """Габариты по осям детали: минимальный по площади прямоугольник по рёбрам выпуклой оболочки.
    -> (длинная сторона, короткая сторона, наклон к ближайшей оси в градусах 0..45)"""
    P = np.asarray(pts, float)
    if len(P) < 3:
        return 0.0, 0.0, 0.0
    H = _convex_hull(P)
    if len(H) < 3:
        lo, hi = P.min(0), P.max(0); return float(max(hi - lo)), float(min(hi - lo)), 0.0
    best = None
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        th = math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(th), math.sin(th)
        Q = H @ np.array([[c, -s], [s, c]])          # поворот на -th
        w = float(Q[:, 0].max() - Q[:, 0].min()); h = float(Q[:, 1].max() - Q[:, 1].min())
        if best is None or w * h < best[0] - 1e-9: best = (w * h, w, h, th)
    _, w, h, th = best
    ang = math.degrees(th) % 90.0
    tilt = ang if ang <= 45.0 else 90.0 - ang
    return max(w, h), min(w, h), tilt


def format_part_dims(info):
    """Строка замера для строки состояния редактора (чистая функция, без tkinter)."""
    if info is None: return 'Наведите на деталь для замера габаритов'
    text = 'Деталь %d/%d: %.2f × %.2f мм' % (info['part_index'], info['part_count'], info['part_w'], info['part_h'])
    if info.get('obb_w') is not None and info.get('tilt_deg', 0.0) > 3.0:
        ref = sorted((info['part_w'], info['part_h'])); obb = sorted((info['obb_w'], info['obb_h']))
        if max(abs(obb[0] - ref[0]), abs(obb[1] - ref[1])) > 0.5:
            text += ' (по осям детали: %.2f × %.2f мм)' % (info['obb_w'], info['obb_h'])
    if info.get('hole_w') is not None:
        text += ' | Отверстие: %.2f × %.2f мм' % (info['hole_w'], info['hole_h'])
    return text


def intersect(p, d, q, e):
    """пересечение прямых p+t*d и q+s*e; None, если почти параллельны (угол < 15 градусов: пересечение неустойчиво)"""
    cr = d[0] * e[1] - d[1] * e[0]
    if abs(cr) < math.sin(math.radians(15)) * np.hypot(*d) * np.hypot(*e): return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / cr
    return p + t * d


def is_simple(P):
    n = len(P)
    if n < 3: return False
    A = P; B = np.roll(P, -1, axis=0)
    for i in range(n):
        a, b = A[i], B[i]
        # ребро i против всех не соседних
        idx = np.array([j for j in range(n) if j != i and (j + 1) % n != i and (i + 1) % n != j])
        if len(idx) == 0: continue
        c, d = A[idx], B[idx]
        def o(p, q, r): return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
        o1 = o(a, b, c); o2 = o(a, b, d); o3 = o(c, d, a); o4 = o(c, d, b)
        if np.any((o1 * o2 < -1e-12) & (o3 * o4 < -1e-12)): return False
    return True


def rnd(P): return np.round(np.asarray(P, float) / STEP) * STEP


def _near_horizontal_axis(pts):
    """Направление ближней к горизонтали оси окна: по самому длинному ребру выпуклой оболочки.
    Для прямоугольника, повёрнутого на 75 градусов, это будет перпендикуляр к длинной стороне."""
    H = _convex_hull(np.asarray(pts, float))
    if len(H) < 2: return np.array([1.0, 0.0])
    best = None
    for i in range(len(H)):
        d = H[(i + 1) % len(H)] - H[i]; L = float(np.hypot(*d))
        if best is None or L > best[0]: best = (L, d)
    u = best[1] / max(best[0], 1e-12)
    if abs(u[0]) < abs(u[1]): u = np.array([-u[1], u[0]])
    return -u if u[0] < 0 else u


def _polygon_centroid(P):
    """Центр площади многоугольника (не среднее вершин: у плотных участков контура среднее смещается)."""
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = 0.5 * float(cr.sum())
    if abs(a) < 1e-9:
        return P.mean(0)
    return np.array([float(((x + x1) * cr).sum()), float(((y + y1) * cr).sum())]) / (6.0 * a)


def _reflect_across(P, o, u):
    """Отразить точки P через прямую (o, u)."""
    V = np.asarray(P, float) - o
    along = (V @ u)[:, None] * u
    return o + 2.0 * along - V


def _signed_side(pt, o, u):
    """Знак стороны точки относительно прямой (o, u): >0 слева от направления u."""
    q = np.asarray(pt, float) - o
    return float(u[0] * q[1] - u[1] * q[0])


def _axis_score(tree, P, o, u):
    """Насколько контур симметричен относительно прямой: среднее расстояние отражённых точек до исходных."""
    d, _ = tree.query(_reflect_across(P, o, u))
    return float(np.mean(d))


def _sample_polygon(P, step=0.5):
    """Точки вдоль рёбер: вершины разрежены, и расстояние «вершина-вершина» врёт об осях симметрии."""
    P = np.asarray(P, float); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; L = float(np.hypot(*(b - a)))
        k = max(1, int(math.ceil(L / step)))
        out.extend(a + (b - a) * (j / k) for j in range(k))
    return np.asarray(out, float)


def find_symmetry_axis(pts):
    """Ось симметрии многоугольника: (точка на оси, единичное направление).
    Кандидаты — главные оси PCA и рёбра выпуклой оболочки; смещение и наклон уточняются сеткой ±2 мм, ±2°."""
    from scipy.spatial import cKDTree
    P = np.asarray(pts, float)
    if len(P) < 3:
        raise FixError('Контур слишком короткий, чтобы искать ось симметрии.')
    o0 = _polygon_centroid(P)
    S = _sample_polygon(P)
    if len(S) > 2500:
        S = S[::int(math.ceil(len(S) / 2500.0))]
    tree = cKDTree(S)
    dirs = []
    try:
        w, V = np.linalg.eigh(np.cov((S - o0).T))
        for j in np.argsort(w)[::-1]:
            v = np.asarray(V[:, j], float); n = float(np.hypot(*v))
            if n > 1e-9: dirs.append(v / n)
    except np.linalg.LinAlgError:
        pass
    H = _convex_hull(P)
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]; n = float(np.hypot(*e))
        if n > 1e-9: dirs.append(e / n)
    uniq = []
    for u in dirs:
        if all(abs(u[0] * v[1] - u[1] * v[0]) > math.sin(math.radians(1.0)) for v in uniq): uniq.append(u)
    if not uniq:
        uniq = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if len(uniq) > 10:                                  # у гладкого контура рёбер оболочки много: оставляем PCA и выборку
        idx = np.linspace(2, len(uniq) - 1, 6).round().astype(int)
        uniq = uniq[:2] + [uniq[i] for i in sorted(set(idx))]

    def rotated(u, deg):
        th = math.radians(deg); c, s = math.cos(th), math.sin(th)
        return np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])

    best = (float('inf'), o0, uniq[0])
    for u in uniq:
        for deg in np.arange(-2.0, 2.0 + 1e-9, 0.5):
            v = rotated(u, deg); nv = np.array([-v[1], v[0]])
            for off in np.arange(-2.0, 2.0 + 1e-9, 0.5):
                o = o0 + nv * off
                sc = _axis_score(tree, S, o, v)
                if sc < best[0]: best = (sc, o, v)
    sc, o, u = best
    for deg in np.arange(-0.5, 0.5 + 1e-9, 0.1):
        v = rotated(u, deg); nv = np.array([-v[1], v[0]])
        for off in np.arange(-0.5, 0.5 + 1e-9, 0.1):
            o2 = o + nv * off
            s2 = _axis_score(tree, S, o2, v)
            if s2 < sc: sc, o, u = s2, o2, v
    for deg in np.arange(-0.1, 0.1 + 1e-9, 0.02):
        v = rotated(u, deg); nv = np.array([-v[1], v[0]])
        for off in np.arange(-0.1, 0.1 + 1e-9, 0.02):
            o2 = o + nv * off
            s2 = _axis_score(tree, S, o2, v)
            if s2 < sc: sc, o, u = s2, o2, v
    return o, u


def mirror_polygon_half(pts, keep_pt, axis_origin, axis_dir):
    """Отражённый контур: половина со стороны keep_pt остаётся, вторая заменяется её отражением через ось."""
    P = np.asarray(pts, float)
    o = np.asarray(axis_origin, float); u = np.asarray(axis_dir, float)
    nu = float(np.hypot(*u))
    if nu < 1e-12:
        raise FixError('Ось симметрии задана неверно.')
    u = u / nu
    n = len(P)
    if n < 3:
        raise FixError('Контур слишком короткий.')
    s = u[0] * (P[:, 1] - o[1]) - u[1] * (P[:, 0] - o[0])
    eps = 1e-9
    crossings = []
    for i in range(n):
        j = (i + 1) % n; sa, sb = s[i], s[j]
        if abs(sa) <= eps and abs(sb) <= eps:
            continue
        if abs(sa) <= eps:
            if s[i - 1] * sb < 0: crossings.append((i - 1, 1.0, P[i].copy()))
            continue
        if abs(sb) <= eps:
            continue
        if sa * sb < 0:
            t = sa / (sa - sb)
            crossings.append((i, float(t), P[i] + t * (P[j] - P[i])))
    uniq = []
    for e, t, q in crossings:
        if all(np.hypot(*(q - r[2])) > 1e-6 for r in uniq): uniq.append((e, t, q))
    if len(uniq) != 2:
        raise FixError('Ось симметрии должна пересекать контур ровно в 2 точках')
    (e1, _, A), (e2, _, B) = uniq

    def chain(ea, eb, qa, qb):
        return [qa] + [P[(ea + 1 + j) % n] for j in range((eb - ea) % n)] + [qb]

    c1 = np.asarray(chain(e1, e2, A, B), float)
    c2 = np.asarray(chain(e2, e1, B, A), float)
    keep_side = _signed_side(keep_pt, o, u)
    kept = c1 if _signed_side(c1.mean(0), o, u) * keep_side >= 0 else c2
    mir = _reflect_across(kept, o, u)[::-1]
    out = []
    for q in np.vstack([kept, mir[1:-1]]):
        if not out or np.hypot(*(q - out[-1])) > 1e-4: out.append(q)
    if len(out) > 1 and np.hypot(*(out[0] - out[-1])) <= 1e-4: out.pop()
    new = np.asarray(out, float)
    if len(new) < 3:
        raise FixError('После отражения контур получился слишком коротким.')
    if not is_simple(new):
        raise FixError('Контур стал бы самопересекающимся. Правка не применена.')
    return new


def _op_factors(op):
    """(fx, fy) из записи масштаба: новый формат {'fx','fy'}, старый {'f': f} или {'f': [fx, fy]}."""
    if 'fx' in op: fx = float(op['fx']); return fx, float(op.get('fy', fx))
    f = op.get('f', 1.0)
    if isinstance(f, (list, tuple)): return float(f[0]), float(f[-1])
    return float(f), float(f)


def compute_scanner_scales(dxf_x, real_x, dxf_y, real_y, cur_sx=1.0, cur_sy=1.0, rot_deg=0):
    """Масштабы сканера по двум контрольным размерам. -> (scanner_sx, scanner_sy).

    dxf_x/real_x - размер по X на чертеже и по штангенциркулю; dxf_y/real_y - то же по Y.
    cur_sx/cur_sy - уже накопленные поправки (масштаб в .s2d); rot_deg - поворот скана.
    При повороте на 90/270 градусов физические оси сканера меняются местами.
    """
    vals = dict(dxf_x=dxf_x, real_x=real_x, dxf_y=dxf_y, real_y=real_y, cur_sx=cur_sx, cur_sy=cur_sy, rot_deg=rot_deg)
    for name, val in vals.items():
        try: v = float(val)
        except (TypeError, ValueError): raise FixError('Некорректное значение %s: %r.' % (name, val))
        if not math.isfinite(v): raise FixError('Некорректное значение %s: %r.' % (name, val))
        if name != 'rot_deg' and v <= 0: raise FixError('Значение %s должно быть больше нуля.' % name)
        vals[name] = v
    fx = vals['real_x'] / vals['dxf_x']; fy = vals['real_y'] / vals['dxf_y']
    if vals['rot_deg'] % 180 == 90: fx, fy = fy, fx
    sx = vals['cur_sx'] * fx; sy = vals['cur_sy'] * fy
    for name, s in (('sx', sx), ('sy', sy)):
        if not (0.5 <= s <= 2.0):
            raise FixError('Поправка масштаба по %s = %.3f вне допустимого диапазона 0.5..2.0. Проверьте введённые размеры.' % (name, s))
    return sx, sy


# ----------------------------------------------------------------------------------------------------------------
# сессия правки
# ----------------------------------------------------------------------------------------------------------------
class Fixer:
    def __init__(self, dxf_path, s2d_path):
        self.prefix, self.ents = read_dxf(dxf_path)
        with np.load(s2d_path) as z:
            self.SC = float(z['SC']); self.M = np.array(z['M'], float); self.X0 = np.array(z['X0'], float)
            self.OFF = float(z['OFF']); self.SX = float(z['SX']); self.SY = float(z['SY'])
            self.bg = np.array(z['bg'])
            self.contours = {int(i): np.array(z['c%d' % int(i)], float) for i in z['ids']}
        self.cut = [k for k, e in enumerate(self.ents) if e['layer'] == 'CUT' and len(e['pts']) >= 3]
        self.face_of = {}
        for k in self.cut: self.face_of[k] = self._match(self.ents[k]['pts'])
        self.undo_stack = []; self.ops = []; self._pyr = None; self.active = None
        self.preview_axis = None

    # ---- привязка многоугольника DXF к измеренному контуру ----
    def _match(self, poly):
        from scipy.spatial import cKDTree
        P = np.vstack([poly, poly[:1]]); seg = np.hypot(*np.diff(P, axis=0).T)
        dens = np.vstack([P[i] + (P[i + 1] - P[i]) * np.linspace(0, 1, max(2, int(seg[i] / 0.2)))[:, None] for i in range(len(P) - 1)])
        tr = cKDTree(dens); best = (1e9, None)
        for fid, C in self.contours.items():
            d, _ = tr.query(C[::max(1, len(C) // 300)]); m = float(np.median(d))
            if m < best[0]: best = (m, fid)
        return best[1] if best[0] < 3.0 else None

    # ---- служебное ----
    def _nearest_poly(self, pt, maxd=BAND_EDGE):
        best = (maxd, None)
        for k in self.cut:
            if self.face_of.get(k) is None: continue
            P = self.ents[k]['pts']; A = P; B = np.roll(P, -1, axis=0); AB = B - A
            t = np.clip(np.sum((pt - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
            d = float(np.min(np.hypot(*(A + AB * t[:, None] - pt).T)))
            if d < best[0]: best = (d, k)
        return best[1]

    def _face_near(self, pts, maxd=BAND_EDGE):
        """деталь, чей измеренный контур ближе всего к кликам (а не нарисованный многоугольник: он как раз может быть неверным).
        У соседних деталей шаблона бывает общая линия реза: тогда выбранной считается деталь self.active (её задаёт select_face_at)."""
        from scipy.spatial import cKDTree
        if not hasattr(self, '_trees'): self._trees = {}
        ds = {}
        for k in self.cut:
            fid = self.face_of.get(k)
            if fid is None: continue
            if fid not in self._trees: self._trees[fid] = cKDTree(self.contours[fid])
            dc = float(np.mean([self._trees[fid].query(q)[0] for q in pts]))
            dp = float(np.mean([self._poly_dist(q, self.ents[k]['pts']) for q in pts]))   # клик может стоять у неверной красной линии
            d = min(dc, dp)
            if d < maxd: ds[k] = d
        if not ds: return None
        dmin = min(ds.values()); cands = [k for k, d in ds.items() if d <= dmin + SHARED_BAND]
        if len(cands) == 1: self.active = cands[0]; return cands[0]
        if self.active in cands: return self.active
        raise SharedLine('Здесь общая линия двух деталей. Кликните внутри той детали, которую хотите исправить.')

    @staticmethod
    def _poly_dist(pt, P):
        A = P; B = np.roll(P, -1, axis=0); AB = B - A
        t = np.clip(np.sum((pt - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
        return float(np.min(np.hypot(*(A + AB * t[:, None] - pt).T)))

    def select_face_at(self, pt):
        """сделать активной деталь, внутри которой лежит точка (для общих линий реза)"""
        for k in self.cut:
            if inside(np.asarray(pt, float), self.ents[k]['pts']): self.active = k; return k
        return None

    def _fit(self, C, lo_pt, hi_pt, poly, band_pick, margin=0.3, min_pts=8):
        """прямая по точкам края C, лежащим около отрезка lo_pt-hi_pt. -> (точка, направление, p95 разброса, точек)"""
        L = float(np.hypot(*(hi_pt - lo_pt))); u = (hi_pt - lo_pt) / L; n = np.array([-u[1], u[0]])
        rel = C - lo_pt; t = rel @ u; d = rel @ n
        sel = (t >= -margin) & (t <= L + margin) & (np.abs(d) <= band_pick)
        if sel.sum() < min_pts: raise FixError('Не нашёл край скана у этого места. Увеличьте картинку и ставьте точки точно по чёрной линии.')
        c, dv = tls(C[sel])
        for _ in range(3):
            nv = np.array([-dv[1], dv[0]]); dd = (C - c) @ nv; tt = (C - c) @ dv
            t0 = (lo_pt - c) @ dv; t1 = (hi_pt - c) @ dv
            s2 = (tt >= min(t0, t1) - margin) & (tt <= max(t0, t1) + margin) & (np.abs(dd) <= BAND_REFIT)
            if s2.sum() < min_pts: break
            sel = s2; c, dv = tls(C[sel])
        nv = np.array([-dv[1], dv[0]]); p95 = float(np.percentile(np.abs((C[sel] - c) @ nv), 95))
        return c, dv, p95, int(sel.sum()), C[sel]

    def _finish_line(self, c, dv, pts, poly, around):
        """выравнивание по оси (если почти по оси) и сдвиг наружу на OFF, как в движке. -> (точка на линии, направление)"""
        th = math.degrees(math.atan2(dv[1], dv[0])) % 180
        nv = np.array([-dv[1], dv[0]])
        mid = c + dv * ((around - c) @ dv)
        # какая сторона наружу: по контуру скана (не по текущему красному контуру: он может быть сдвинут), точка mid лежит на самом контуре
        out_n = -nv if inside(mid + nv * 0.4, poly) else nv
        # выравнивание по оси: то же правило, что в движке. Только если точки края действительно лежат на оси (разброс по координате <= 0.30 мм),
        # а не просто на слегка наклонной прямой: настоящий наклон в доли градуса сохраняется
        span = float(np.ptp(pts @ dv)); axtol = AXIS_TOL_DEG if span >= 3 else AXIS_TOL_SHORT_DEG
        if min(th, 180 - th) < axtol:
            yy = pts[:, 1]; dev = float(np.percentile(np.abs(yy - np.median(yy)), 95))
            if dev <= 0.30:
                y = float(np.median(yy)); c2 = np.array([mid[0], y]); out_y = np.array([0.0, 1.0 if out_n[1] > 0 else -1.0])
                return c2 + out_y * self.OFF, np.array([1.0, 0.0])
        if abs(th - 90) < axtol:
            xx = pts[:, 0]; dev = float(np.percentile(np.abs(xx - np.median(xx)), 95))
            if dev <= 0.30:
                x = float(np.median(xx)); c2 = np.array([x, mid[1]]); out_x = np.array([1.0 if out_n[0] > 0 else -1.0, 0.0])
                return c2 + out_x * self.OFF, np.array([0.0, 1.0])
        return mid + out_n * self.OFF, dv

    def _push_undo(self, k, old, op):
        self.preview_axis = None
        self.undo_stack.append((k, old, op)); self.ops.append(op)

    def clear_preview(self):
        self.preview_axis = None

    # ---- правка 1: прямая по двум точкам ----
    def fix_line(self, p1, p2):
        p1 = np.asarray(p1, float); p2 = np.asarray(p2, float); L = float(np.hypot(*(p2 - p1)))
        if L < 1.5: raise FixError('Отрезок слишком короткий. Поставьте две точки подальше друг от друга на прямом участке края.')
        mid = (p1 + p2) / 2; k = self._face_near([p1, mid, p2])
        if k is None: raise FixError('Рядом с этим местом нет контура детали.')
        V = self.ents[k]['pts'].copy(); n = len(V); C = self.contours[self.face_of[k]]
        c, dv, p95, npts, pts = self._fit(C, p1, p2, V, BAND_PICK)
        if p95 > 0.35: raise FixError('Здесь край не прямой (разброс %.2f мм). Выберите более прямой участок или поставьте точки ближе друг к другу.' % p95)
        t_lo, t_hi = sorted([float((p1 - c) @ dv), float((p2 - c) @ dv)]); nv = np.array([-dv[1], dv[0]])
        # какие рёбра контура заменяет новая прямая
        flag = np.zeros(n, bool); ovl = np.zeros(n)
        for e in range(n):
            a, b = V[e], V[(e + 1) % n]; ta, tb = float((a - c) @ dv), float((b - c) @ dv); da, db = float((a - c) @ nv), float((b - c) @ nv)
            lo, hi = min(ta, tb), max(ta, tb); o = min(hi, t_hi + 0.3) - max(lo, t_lo - 0.3)
            if o > 0 and max(abs(da), abs(db)) <= TOUCH: flag[e] = True; ovl[e] = o
        if not flag.any(): raise FixError('Рядом нет ребра контура: проверьте положение точек.')
        seed = int(np.argmax(ovl)); k0 = k1 = seed
        while flag[(k0 - 1) % n] and (k0 - 1) % n != k1 and (seed - k0 + 1) < n - 1: k0 = (k0 - 1) % n
        while flag[(k1 + 1) % n] and (k1 + 1) % n != k0 and (k1 - seed + 1) < n - 1: k1 = (k1 + 1) % n
        m = ((k1 - k0) % n) + 2                       # вершин в заменяемой цепочке
        # Прямая уточняется по всей длине заменяемых рёбер (как в движке: ребро подгоняется целиком). Иначе по короткому куску
        # настоящий наклон в доли градуса был бы принят за ось и «выпрямлен».
        chain = [V[(k0 + j) % n] for j in range(m)]
        tmin, tmax = min(float((q - c) @ dv) for q in chain) + 0.5, max(float((q - c) @ dv) for q in chain) - 0.5
        if tmax - tmin >= 2.0:
            for _ in range(3):
                nv_ = np.array([-dv[1], dv[0]]); tt = (C - c) @ dv; dd = (C - c) @ nv_
                s3 = (tt >= tmin) & (tt <= tmax) & (np.abs(dd) <= BAND_REFIT)
                if s3.sum() < 8: break
                pts = C[s3]; c, dv = tls(pts)
            nv_ = np.array([-dv[1], dv[0]]); p95 = float(np.percentile(np.abs((pts - c) @ nv_), 95)); npts = len(pts)
            if p95 > 0.35: raise FixError('Здесь край не прямой на всей длине (разброс %.2f мм). Выберите участок покороче.' % p95)
        c, dv = self._finish_line(c, dv, pts, self.contours[self.face_of[k]], mid)
        if m >= n - 1: raise FixError('Эта прямая охватывает весь контур детали, так нельзя.')
        v_in, v_out = V[k0], V[(k1 + 1) % n]
        pa, pb = V[(k0 - 1) % n], V[k0]; pc, pd = V[(k1 + 1) % n], V[(k1 + 2) % n]
        P_in = intersect(c, dv, pa, pb - pa); P_out = intersect(c, dv, pc, pd - pc)
        if P_in is None: P_in = c + dv * ((v_in - c) @ dv)
        if P_out is None: P_out = c + dv * ((v_out - c) @ dv)
        P_in, P_out = rnd(P_in), rnd(P_out)
        if np.hypot(*(P_in - v_in)) > MAX_SHIFT or np.hypot(*(P_out - v_out)) > MAX_SHIFT:
            raise FixError('Угол уехал бы слишком далеко (больше %d мм). Проверьте, что точки стоят на нужном крае.' % MAX_SHIFT)
        if np.hypot(*(P_out - P_in)) < 0.3: raise FixError('Получился слишком короткий отрезок.')
        new = np.array([V[(k1 + 2 + j) % n] for j in range(n - m)] + [P_in, P_out])
        if not is_simple(new): raise FixError('Контур стал бы самопересекающимся. Правка не применена.')
        old = self.ents[k]['pts'].copy(); self.ents[k]['pts'] = new
        self._push_undo(k, old, dict(type='line', p1=[float(x) for x in p1], p2=[float(x) for x in p2]))
        return 'Прямая построена по %d точкам края, разброс %.2f мм. Заменено рёбер: %d.' % (npts, p95, ((k1 - k0) % n) + 1)

    # ---- правка 2: угол ----
    def fix_corner(self, p):
        p = np.asarray(p, float); k = self._face_near([p])
        if k is None: raise FixError('Рядом нет контура детали. Кликните ближе к углу.')
        P = self.ents[k]['pts']; d = np.hypot(*(P - p).T); i = int(np.argmin(d))
        if d[i] > BAND_EDGE: raise FixError('Рядом нет угла контура. Кликните ближе к углу.')
        V = self.ents[k]['pts'].copy(); n = len(V); C = self.contours[self.face_of[k]]
        lines = []
        for a_i, b_i in ((((i - 1) % n), i), (i, (i + 1) % n)):
            a, b = V[a_i], V[b_i]; Le = float(np.hypot(*(b - a)))
            if Le < 1.6: raise FixError('Соседний участок слишком короткий (%.1f мм). Исправьте его инструментом «Прямая по краю».' % Le)
            u = (b - a) / Le
            lo = a + u * 0.35 if a_i != i else a + u * 0.35; hi = b - u * 0.35
            c, dv, p95, npts, pts = self._fit(C, lo, hi, V, 0.6, margin=0.0)
            if p95 > 0.35: raise FixError('Один из краёв у угла не прямой (разброс %.2f мм). Используйте «Прямая по краю».' % p95)
            lines.append(self._finish_line(c, dv, pts, C, (a + b) / 2))
        P_new = intersect(lines[0][0], lines[0][1], lines[1][0], lines[1][1])
        if P_new is None: raise FixError('Края почти параллельны, угла нет. Используйте «Прямая по краю».')
        P_new = rnd(P_new)
        if np.hypot(*(P_new - V[i])) > 6.0: raise FixError('Угол уехал бы слишком далеко. Правка не применена.')
        new = V.copy(); new[i] = P_new
        if not is_simple(new): raise FixError('Контур стал бы самопересекающимся. Правка не применена.')
        old = V; self.ents[k]['pts'] = new
        self._push_undo(k, old, dict(type='corner', p=[float(x) for x in p]))
        return 'Угол перестроен по пересечению двух прямых, сдвиг %.2f мм.' % float(np.hypot(*(P_new - old[i])))


    # ---- правка 3: дуга ----
    def _turns(self, V):
        n = len(V); t = np.zeros(n)
        for i in range(n):
            a, b, c = V[i - 1], V[i], V[(i + 1) % n]; u, v = b - a, c - b
            t[i] = math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))
        return t

    def chain_at(self, k, e):
        """цепочка звеньев-кусков гладкой кривой вокруг звена e детали k: (первое звено, последнее звено) или None.
        Звено входит, если оно короткое и на вершинах гладкий поворот в одну сторону (S-образный перегиб обрывает цепочку)."""
        V = self.ents[k]['pts']; n = len(V); t = self._turns(V)
        ln = np.hypot(*(np.roll(V, -1, axis=0) - V).T)
        if ln[e] > ARC_EDGE_MAX: return None
        def smooth(j): return abs(t[j % n]) <= ARC_TURN_MAX
        if not (smooth(e) or smooth(e + 1)): return None
        sgn = [0]
        def ok_sign(j):
            tj = t[j % n]
            if abs(tj) < 2.0: return True
            if sgn[0] == 0: sgn[0] = 1 if tj > 0 else -1; return True
            return (tj > 0) == (sgn[0] > 0)
        a = b = e
        for j in (e, e + 1):
            if smooth(j) and abs(t[j % n]) >= 2.0 and sgn[0] == 0: sgn[0] = 1 if t[j % n] > 0 else -1
        while (b - a + 1) < n - 2:                                  # вперёд: вершина b+1 между звеньями b и b+1
            j = b + 1
            if ln[j % n] <= ARC_EDGE_MAX and smooth(j) and ok_sign(j): b += 1
            else: break
        while (b - a + 1) < n - 2:                                  # назад: вершина a между звеньями a-1 и a
            if ln[(a - 1) % n] <= ARC_EDGE_MAX and smooth(a) and ok_sign(a): a -= 1
            else: break
        if b - a + 1 < 3: return None
        return a % n, b % n

    @staticmethod
    def _circle(P):
        """окружность по точкам: алгебраическая подгонка, затем уточнение по расстояниям. -> (центр, радиус)"""
        x, y = P[:, 0], P[:, 1]; m = P.mean(0); u, v = x - m[0], y - m[1]
        A = np.c_[u, v, np.ones(len(u))]; b = u * u + v * v
        sol = np.linalg.lstsq(A, b, rcond=None)[0]; c = np.array([sol[0] / 2, sol[1] / 2]); r = math.sqrt(max(sol[2] + c @ c, 1e-12))
        c = c + m
        for _ in range(8):
            d = P - c; rr = np.hypot(d[:, 0], d[:, 1]); rr = np.maximum(rr, 1e-9)
            J = np.c_[-d[:, 0] / rr, -d[:, 1] / rr, -np.ones(len(rr))]; res = rr - r
            step = np.linalg.lstsq(J, -res, rcond=None)[0]; c = c + step[:2]; r = r + step[2]
            if np.hypot(*step[:2]) < 1e-6 and abs(step[2]) < 1e-6: break
        return c, float(r)

    def _spline_curve(self, pts, sv, C, Ltot):
        """плавная кривая по точкам края (когда это не окружность): сглаживающий сплайн, затем сдвиг на OFF наружу. -> (ломаная, разброс p95)"""
        from scipy.interpolate import splprep, splev
        from scipy.spatial import cKDTree
        o = np.argsort(sv); P = pts[o]; S = sv[o]
        nb = max(6, int((S[-1] - S[0]) / 0.6)); edges = np.linspace(S[0], S[-1] + 1e-9, nb + 1); B = []
        for j in range(nb):
            m = (S >= edges[j]) & (S < edges[j + 1])
            if m.sum() >= 1: B.append(P[m].mean(0))
        B = np.array(B)
        if len(B) < 5: raise FixError('Слишком мало точек края для кривой.')
        tck, _ = splprep([B[:, 0], B[:, 1]], s=len(B) * 0.07 ** 2, k=3)
        probe = np.array(splev(np.linspace(0, 1, 400), tck)).T; plen = float(np.sum(np.hypot(*np.diff(probe, axis=0).T)))
        u = np.linspace(0, 1, max(20, int(plen / 0.25))); X, Y = splev(u, tck); dX, dY = splev(u, tck, der=1)
        Q = np.c_[X, Y]; T = np.c_[dX, dY]; T = T / np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-12)[:, None]
        p95 = float(np.percentile(cKDTree(Q).query(pts)[0], 95))
        Nn = np.c_[T[:, 1], -T[:, 0]]
        # какая сторона наружу: проверяем по измеренному контуру в нескольких точках и берём большинство вдоль всей кривой
        votes = []
        for j in range(0, len(Q), max(1, len(Q) // 12)): votes.append(inside(Q[j] + Nn[j] * 0.4, C))
        if np.mean(votes) > 0.5: Nn = -Nn
        Q = Q + Nn * self.OFF
        e0 = Q[0] - Q[1]; e0 /= max(np.hypot(*e0), 1e-9); e1 = Q[-1] - Q[-2]; e1 /= max(np.hypot(*e1), 1e-9)
        Q = np.vstack([Q[0] + e0 * 2.0, Q[0] + e0 * 1.0, Q, Q[-1] + e1 * 1.0, Q[-1] + e1 * 2.0])      # небольшое продолжение: стена может пересечь кривую чуть дальше
        return Q, p95

    @staticmethod
    def _cut_curve(Q, old, wall, side):
        """обрезать ломаную Q на стене (la, lb) или, если стены нет, в ближайшей к old точке. side 0 = начало, 1 = конец. -> новая ломаная"""
        best = None
        if wall is not None:
            la, lb = wall; u = lb - la; L = float(np.hypot(*u))
            if L > 1e-9:
                u = u / L; nrm = np.array([-u[1], u[0]]); d = (Q - la) @ nrm
                for j in range(len(Q) - 1):
                    if d[j] == 0 or d[j] * d[j + 1] < 0 or d[j + 1] == 0:
                        t = d[j] / (d[j] - d[j + 1]) if d[j] != d[j + 1] else 0.0
                        X = Q[j] + (Q[j + 1] - Q[j]) * t; dd = float(np.hypot(*(X - old)))
                        if best is None or dd < best[0]: best = (dd, j, X)
        if best is None:
            for j in range(len(Q) - 1):
                A_, B_ = Q[j], Q[j + 1]; ab = B_ - A_; t = float(np.clip(((old - A_) @ ab) / max(ab @ ab, 1e-12), 0, 1)); X = A_ + ab * t; dd = float(np.hypot(*(X - old)))
                if best is None or dd < best[0]: best = (dd, j, X)
        _, j, X = best
        return np.vstack([X, Q[j + 1:]]) if side == 0 else np.vstack([Q[:j + 1], X])

    def fix_arc(self, p1, p2=None):
        """восстановить дугу или плавную кривую по точкам края скана на цепочке звеньев-кусков кривой. Одна точка: цепочка целиком; две точки: только участок между ними.
        Если край похож на окружность, строится дуга окружности, иначе плавная кривая (сплайн)."""
        p1 = np.asarray(p1, float); p2 = None if p2 is None else np.asarray(p2, float)
        k = self._face_near([p1] if p2 is None else [p1, (p1 + p2) / 2, p2])
        if k is None: raise FixError('Рядом с этим местом нет контура детали.')
        V = self.ents[k]['pts'].copy(); n = len(V); C = self.contours[self.face_of[k]]
        def edge_near(p):
            A = V; B = np.roll(V, -1, axis=0); AB = B - A
            t = np.clip(np.sum((p - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
            return int(np.argmin(np.hypot(*(A + AB * t[:, None] - p).T)))
        e1 = edge_near(p1); ch = self.chain_at(k, e1)
        if ch is None: raise FixError('Здесь нет дуги: рядом прямой участок или угол. Для прямого края кликните по нему, для угла рядом с вершиной.')
        a, b = ch; m_edges = ((b - a) % n) + 1
        full = True
        if p2 is not None:
            e2 = edge_near(p2)
            off1, off2 = (e1 - a) % n, (e2 - a) % n
            if off1 >= m_edges or off2 >= m_edges: raise FixError('Вторая точка вне этой дуги. Поставьте обе точки на одной дуге.')
            lo, hi = sorted((off1, off2)); full = (lo == 0 and hi == m_edges - 1)
            a, b = (a + lo) % n, (a + hi) % n; m_edges = hi - lo + 1
        i0, i1 = a, (b + 1) % n                                     # первая и последняя вершины заменяемого участка
        chain = [V[(i0 + j) % n] for j in range(m_edges + 1)]
        Ch = np.array(chain); seg = np.diff(Ch, axis=0); sl = np.hypot(seg[:, 0], seg[:, 1]); cum = np.r_[0, np.cumsum(sl)]; Ltot = float(cum[-1])
        best_d = np.full(len(C), 1e9); best_s = np.zeros(len(C))
        for j in range(len(seg)):
            u = seg[j] / max(sl[j], 1e-9); tt = np.clip((C - Ch[j]) @ u, 0, sl[j]); d = np.hypot(*(C - (Ch[j] + np.outer(tt, u))).T)
            upd = d < best_d; best_d[upd] = d[upd]; best_s[upd] = cum[j] + tt[upd]
        margin = 0.6
        sel = (best_d <= 0.9) & (best_s >= margin) & (best_s <= Ltot - margin)
        if sel.sum() < 12: raise FixError('Не нашёл край скана вдоль этой дуги.')
        pts = C[sel]; sv = best_s[sel]; c, r = self._circle(pts)
        for _ in range(3):                                          # выбросы (соседняя стенка, пыль) отбрасываем
            rs = np.abs(np.hypot(*(pts - c).T) - r); keep = rs <= max(0.3, 2.5 * float(np.median(rs)))
            if keep.sum() < 12 or keep.all(): break
            pts = pts[keep]; sv = sv[keep]; c, r = self._circle(pts)
        rs = np.abs(np.hypot(*(pts - c).T) - r); p95 = float(np.percentile(rs, 95))
        is_circle = p95 <= ARC_RES_MAX and 0.8 <= r <= 3000
        t_all = self._turns(V); ln = np.hypot(*(np.roll(V, -1, axis=0) - V).T)
        # конец цепочки упирается в стену, если соседнее звено длинное или за вершиной резкий излом (а не просто перегиб кривой)
        wall0 = full and ln[(i0 - 1) % n] >= 1.0 and (ln[(i0 - 1) % n] > ARC_EDGE_MAX or abs(t_all[i0]) > ARC_TURN_MAX)
        wall1 = full and ln[i1 % n] >= 1.0 and (ln[i1 % n] > ARC_EDGE_MAX or abs(t_all[i1]) > ARC_TURN_MAX)
        sm = min(max(np.searchsorted(cum, Ltot / 2), 1), len(cum) - 1); f_ = (Ltot / 2 - cum[sm - 1]) / max(sl[sm - 1], 1e-9); mid_old = Ch[sm - 1] + seg[sm - 1] * f_
        if is_circle:
            convex = inside(c, C); Rd = r + (self.OFF if convex else -self.OFF)
            if Rd < 0.3: raise FixError('Радиус контура получился слишком малым.')
            def end_point(old, la, lb, wall):
                rad = c + Rd * (old - c) / max(np.hypot(*(old - c)), 1e-9)
                if not wall: return rad
                u = lb - la; L = float(np.hypot(*u))
                if L < 1e-9: return rad
                u = u / L; foot = la + u * ((c - la) @ u); h = float(np.hypot(*(c - foot)))
                if abs(h - Rd) <= 0.08: return foot                    # стена касается дуги
                if h > Rd + 0.08: return rad
                w = math.sqrt(max(Rd * Rd - h * h, 0.0)); cand = [foot + u * w, foot - u * w]
                return cand[0] if np.hypot(*(cand[0] - old)) <= np.hypot(*(cand[1] - old)) else cand[1]
            P0 = end_point(V[i0], V[(i0 - 1) % n], V[i0], wall0); P1 = end_point(V[i1], V[i1], V[(i1 + 1) % n], wall1)
            a0 = math.atan2(P0[1] - c[1], P0[0] - c[0]); a1 = math.atan2(P1[1] - c[1], P1[0] - c[0])
            best = None
            for sg in (1, -1):
                sw = (((a1 - a0) * sg) % (2 * math.pi)) * sg; am = a0 + sw / 2; pm = c + Rd * np.array([math.cos(am), math.sin(am)]); dd = float(np.hypot(*(pm - mid_old)))
                if best is None or dd < best[0]: best = (dd, sw)
            sw = best[1]
            if abs(sw) < math.radians(2): raise FixError('Дуга получилась слишком короткой.')
            dth = 2 * math.acos(max(0.0, 1 - ARC_SAG / Rd)); npts = max(2, int(math.ceil(abs(sw) / max(dth, 1e-3))) + 1)
            ang = a0 + np.linspace(0, sw, npts); Q = rnd(np.c_[c[0] + Rd * np.cos(ang), c[1] + Rd * np.sin(ang)])
            how = 'Дуга окружности, радиус %.2f мм' % Rd; info = dict(kind='circle', c=c, R=Rd, convex=convex, span=math.degrees(abs(sw)))
        else:
            if r < 0.8 and p95 > 0.6: raise FixError('Здесь край не похож на плавную дугу: возможно, есть угол. Выберите участок покороче двумя точками.')
            Qc, sp95 = self._spline_curve(pts, sv, C, Ltot)
            if sp95 > 0.30: raise FixError('Здесь край не похож на плавную кривую (разброс %.2f мм): внутри, скорее всего, есть угол. Выберите участок покороче двумя точками.' % sp95)
            Qc = self._cut_curve(Qc, V[i0], (V[(i0 - 1) % n], V[i0]) if wall0 else None, 0)
            Qc = self._cut_curve(Qc, V[i1], (V[i1], V[(i1 + 1) % n]) if wall1 else None, 1)
            if len(Qc) < 3: raise FixError('Кривая получилась слишком короткой.')
            import cv2
            Q = cv2.approxPolyDP(Qc.astype(np.float32).reshape(-1, 1, 2), 0.02, False)[:, 0, :].astype(float)
            Q[0] = Qc[0]; Q[-1] = Qc[-1]; Q = rnd(Q)
            how = 'Плавная кривая (не окружность)'; info = dict(kind='spline', c=None, R=None, convex=None, span=None)
            p95 = sp95
        keepq = [0] + [j for j in range(1, len(Q)) if np.hypot(*(Q[j] - Q[j - 1])) > 1e-9]; Q = Q[keepq]
        if len(Q) < 3: raise FixError('Дуга получилась слишком короткой.')
        if np.hypot(*(Q[0] - V[i0])) > MAX_SHIFT or np.hypot(*(Q[-1] - V[i1])) > MAX_SHIFT:
            raise FixError('Конец дуги уехал бы слишком далеко (больше %d мм). Проверьте, что точки стоят на нужной дуге.' % MAX_SHIFT)
        m_v = m_edges + 1
        if m_v >= n: raise FixError('Эта дуга охватывает весь контур детали, так нельзя.')
        rest = [V[(i1 + 1 + j) % n] for j in range(n - m_v)]
        new = np.array(rest + [q for q in Q])
        if not is_simple(new): raise FixError('Контур стал бы самопересекающимся. Правка не применена.')
        old = self.ents[k]['pts'].copy(); self.ents[k]['pts'] = new
        self._push_undo(k, old, dict(type='arc', p1=[float(x) for x in p1], p2=None if p2 is None else [float(x) for x in p2]))
        self.last_arc = info
        return '%s, построено по %d точкам края, разброс %.2f мм.' % (how, len(pts), p95)

    # ---- один вход для всех правок ----
    def classify(self, p):
        """что исправлять по клику p: ('arc'|'corner'|'line', k, номер звена, номер вершины)"""
        p = np.asarray(p, float); k = self._face_near([p])
        if k is None: raise FixError('Рядом с этим местом нет контура детали. Кликните ближе к краю.')
        V = self.ents[k]['pts']; n = len(V)
        A = V; B = np.roll(V, -1, axis=0); AB = B - A
        t = np.clip(np.sum((p - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
        de = np.hypot(*(A + AB * t[:, None] - p).T); e = int(np.argmin(de))
        if de[e] > BAND_EDGE: raise FixError('Рядом нет контура. Кликните ближе к краю детали.')
        dv = np.hypot(*(V - p).T); i = int(np.argmin(dv))
        ln = np.hypot(*AB.T)
        if self.chain_at(k, e) is not None: return 'arc', k, e, i
        if dv[i] <= 1.5 and ln[(i - 1) % n] >= 1.6 and ln[i] >= 1.6 and self.chain_at(k, (i - 1) % n) is None and self.chain_at(k, i) is None: return 'corner', k, e, i
        return 'line', k, e, i

    def fix_auto(self, p1, p2=None, mode='auto'):
        """исправить то, на что показал клик: прямую, угол или дугу. mode: 'auto' | 'line' | 'corner' | 'arc'. -> (вид, сообщение)"""
        p1 = np.asarray(p1, float); p2 = None if p2 is None else np.asarray(p2, float)
        if mode == 'auto':
            kind, k, e, i = self.classify(p1)
        else:
            kind = mode; k = self._face_near([p1]); 
            if k is None: raise FixError('Рядом с этим местом нет контура детали.')
        if kind == 'arc': return 'arc', self.fix_arc(p1, p2)
        if kind == 'corner': return 'corner', self.fix_corner(p1)
        if p2 is None:                                              # один клик по ребру: берём его середину целиком
            V = self.ents[k]['pts']; n = len(V)
            if mode != 'auto':
                A = V; B = np.roll(V, -1, axis=0); AB = B - A
                t = np.clip(np.sum((p1 - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
                e = int(np.argmin(np.hypot(*(A + AB * t[:, None] - p1).T)))
            a, b = V[e], V[(e + 1) % n]
            if np.hypot(*(b - a)) < 3.0: raise FixError('Ребро слишком короткое для одного клика. Включите «Участок двумя кликами» или исправьте угол рядом.')
            q1, q2 = a + (b - a) * 0.25, a + (b - a) * 0.75
            return 'line', self.fix_line(q1, q2)
        return 'line', self.fix_line(p1, p2)

    def preview(self, p1, p2=None, mode='auto'):
        """что получится, без применения. -> (вид, сообщение, k, старый многоугольник, новый многоугольник)"""
        self.preview_axis = None
        kind, msg = self.fix_auto(p1, p2, mode)
        k, old, op = self.undo_stack[-1]; new = self.ents[k]['pts'].copy()
        self.undo()
        return kind, msg, k, old, new

    def _cut_at(self, pt, tol_mm=3.0):
        """Индекс CUT-сущности под точкой: та же деталь, которую выбрал бы inspect_at (наименьшая по площади)."""
        p = np.asarray(pt, float); best = None
        for i, k in enumerate(self.cut):
            P = self.ents[k]['pts']
            if inside(p, P):
                area = abs(float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))) * 0.5
                if best is None or area < best[0]: best = (area, i, k)
        if best is None:
            for i, k in enumerate(self.cut):
                d = self._poly_dist(p, self.ents[k]['pts'])
                if d <= tol_mm and (best is None or d < best[0]): best = (d, i, k)
        return None if best is None else best[2]

    def fix_symmetry(self, keep_pt, axis=None, preview=False):
        """Отзеркалить половину детали: сторона keep_pt остаётся, вторая заменяется её отражением.
        axis=(точка, направление) или None — тогда ось ищется автоматически. -> сообщение
        (preview=True -> dict с новым контуром, состояние не меняется)."""
        keep_pt = np.asarray(keep_pt, float)
        if self.inspect_at(keep_pt) is None:
            raise FixError('Рядом с этим местом нет контура детали. Кликните внутри детали.')
        k = self._cut_at(keep_pt)
        if k is None:
            raise FixError('Не нашёл контур детали для отражения.')
        old = self.ents[k]['pts'].copy()
        if axis is None:
            o, u = find_symmetry_axis(old)
        else:
            o = np.asarray(axis[0], float); u = np.asarray(axis[1], float)
            nu = float(np.hypot(*u))
            if nu < 1e-12:
                raise FixError('Ось симметрии задана неверно.')
            u = u / nu
        new = mirror_polygon_half(old, keep_pt, o, u)
        text = 'Симметрия: отражена половина, вершин %d → %d.' % (len(old), len(new))
        if preview:
            self.preview_axis = (np.asarray(o, float).copy(), np.asarray(u, float).copy())
            return dict(kind='symmetry', text=text, k=k, old=old, new=new, axis=(o, u))
        self.ents[k]['pts'] = new
        self._push_undo(k, old, dict(type='symmetry', keep=[float(x) for x in keep_pt],
                                     axis=[[float(o[0]), float(o[1])], [float(u[0]), float(u[1])]]))
        return text

    @staticmethod
    def diff_segments(old, new):
        """рёбра, которых нет в другом многоугольнике: (убранные старые, новые)"""
        def edges(P): return [(tuple(np.round(P[i], 3)), tuple(np.round(P[(i + 1) % len(P)], 3))) for i in range(len(P))]
        eo, en = edges(old), edges(new); so = set(eo) | {(b, a) for a, b in eo}; sn = set(en) | {(b, a) for a, b in en}
        return [(np.array(a), np.array(b)) for a, b in eo if (a, b) not in sn], [(np.array(a), np.array(b)) for a, b in en if (a, b) not in so]

    # ---- контрольный размер ----
    def _snap(self, p, vertex_r=1.0, edge_r=4.0):
        """прижать клик к вершине (ближе vertex_r) или к ближайшему ребру (ближе edge_r) контура деталей. -> (точка, тип, (k, индекс ребра) | None)"""
        best = None
        for k in self.cut:
            P = self.ents[k]['pts']; n = len(P); dv = np.hypot(*(P - p).T); i = int(np.argmin(dv))
            if dv[i] <= vertex_r and (best is None or dv[i] < best[0]): best = (float(dv[i]), P[i].copy(), 'vertex', (k, i))
        if best: return best[1], best[2], best[3]
        for k in self.cut:
            P = self.ents[k]['pts']; A = P; B = np.roll(P, -1, axis=0); AB = B - A
            t = np.clip(np.sum((p - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-12), 0, 1)
            Q = A + AB * t[:, None]; d = np.hypot(*(Q - p).T); e = int(np.argmin(d))
            if d[e] <= edge_r and (best is None or d[e] < best[0]): best = (float(d[e]), Q[e], 'edge', (k, e))
        if best is None: raise FixError('Рядом с этим местом нет контура. Кликните ближе к краю детали.')
        return best[1], best[2], best[3]

    def measure(self, p1, p2):
        """размер по двум кликам. Клик у вершины даёт вершину, иначе точку на ребре. Если оба клика на параллельных рёбрах, это расстояние между ними
        (как мерит штангенциркуль), иначе расстояние между точками. -> (мм, точка1, точка2, как)"""
        a, ta, ia = self._snap(np.asarray(p1, float)); b, tb, ib = self._snap(np.asarray(p2, float))
        if ta == 'edge' and tb == 'edge':
            def dirn(ref):
                k, e = ref; P = self.ents[k]['pts']; v = P[(e + 1) % len(P)] - P[e]; return v / max(np.hypot(*v), 1e-9)
            u1, u2 = dirn(ia), dirn(ib)
            if abs(u1[0] * u2[1] - u1[1] * u2[0]) < math.sin(math.radians(3)) and ia != ib:
                n1 = np.array([-u1[1], u1[0]]); return abs(float((b - a) @ n1)), a, b, 'расстояние между параллельными краями'
        return float(np.hypot(*(b - a))), a, b, 'расстояние между точками'

    def inspect_at(self, pt_mm, tol_mm=3.0):
        """Деталь под точкой: габариты по осям чертежа и по осям детали, отверстие рядом.
        -> dict(part_index, part_count, part_w, part_h, obb_w, obb_h, tilt_deg, hole_w, hole_h) или None"""
        p = np.asarray(pt_mm, float)
        best = None
        for i, k in enumerate(self.cut):
            P = self.ents[k]['pts']
            if inside(p, P):
                area = abs(float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))) * 0.5
                if best is None or area < best[0]: best = (area, i, k)
        if best is None:
            near = None
            for i, k in enumerate(self.cut):
                d = self._poly_dist(p, self.ents[k]['pts'])
                if d <= tol_mm and (near is None or d < near[0]): near = (d, i, k)
            if near is None: return None
            best = near
        _, i, k = best
        P = self.ents[k]['pts']; lo, hi = P.min(0), P.max(0)
        obb_w, obb_h, tilt = min_area_dims(P)
        info = dict(part_index=i + 1, part_count=len(self.cut), part_w=float(hi[0] - lo[0]), part_h=float(hi[1] - lo[1]),
                    obb_w=obb_w, obb_h=obb_h, tilt_deg=tilt, hole_w=None, hole_h=None)
        hole = None
        for e in self.ents:
            if e['layer'] != 'HOLES' or len(e['pts']) < 3: continue
            d = -1.0 if inside(p, e['pts']) else self._poly_dist(p, e['pts'])
            if d <= tol_mm and (hole is None or d < hole[0]): hole = (d, e['pts'])
        if hole is not None:
            lo2, hi2 = hole[1].min(0), hole[1].max(0)
            info['hole_w'] = float(hi2[0] - lo2[0]); info['hole_h'] = float(hi2[1] - lo2[1])
        return info

    # ---- правка внутреннего окна (HOLES) по точным размерам ----
    def hole_at(self, pt_mm, tol_mm=3.0):
        """Внутреннее окно (HOLES) под точкой: наименьшее по площади, содержащее точку, иначе ближайшая стенка в пределах tol_mm.
        -> dict(ent_idx, cx, cy, w, h, obb_w, obb_h, tilt_deg, pts) или None"""
        p = np.asarray(pt_mm, float)
        best = None
        for k, e in enumerate(self.ents):
            if e['layer'] != 'HOLES' or len(e['pts']) < 3: continue
            P = e['pts']
            if not inside(p, P): continue
            area = abs(float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))) * 0.5
            if best is None or area < best[0]: best = (area, k)
        if best is None:
            for k, e in enumerate(self.ents):
                if e['layer'] != 'HOLES' or len(e['pts']) < 3: continue
                d = self._poly_dist(p, e['pts'])
                if d <= tol_mm and (best is None or d < best[0]): best = (d, k)
        if best is None: return None
        P = self.ents[best[1]]['pts']; lo, hi = P.min(0), P.max(0)
        obb_w, obb_h, tilt = min_area_dims(P)
        return dict(ent_idx=best[1], cx=float((lo[0] + hi[0]) / 2), cy=float((lo[1] + hi[1]) / 2),
                    w=float(hi[0] - lo[0]), h=float(hi[1] - lo[1]), obb_w=obb_w, obb_h=obb_h, tilt_deg=tilt, pts=P.copy())

    def fix_hole(self, pt_mm, width, height, dx=0.0, dy=0.0):
        """Задать окну (HOLES) точные размеры width × height и сдвинуть центр на (dx, dy). -> сообщение"""
        vals = (width, height, dx, dy)
        if not all(isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)) for v in vals):
            raise FixError('Размеры окна должны быть конечными числами: ширина, высота, сдвиг X и сдвиг Y.')
        width, height, dx, dy = float(width), float(height), float(dx), float(dy)
        if width < 0.2 or height < 0.2:
            raise FixError('Размеры окна должны быть не меньше 0.2 мм: проверьте ширину и высоту (например, 20,0 и 3,5).')
        info = self.hole_at(pt_mm)
        if info is None: raise FixError('В этом месте нет внутреннего окна (HOLES)')
        k = info['ent_idx']; c = np.array([info['cx'] + dx, info['cy'] + dy], float)
        a, b = width / 2.0, height / 2.0
        if info['tilt_deg'] <= 3.0:
            new = np.array([[c[0] - a, c[1] - b], [c[0] + a, c[1] - b], [c[0] + a, c[1] + b], [c[0] - a, c[1] + b]])
        else:
            u = _near_horizontal_axis(info['pts']); v = np.array([-u[1], u[0]])
            new = np.array([c - u * a - v * b, c + u * a - v * b, c + u * a + v * b, c - u * a + v * b])
        new = rnd(new)
        old = self.ents[k]['pts'].copy(); self.ents[k]['pts'] = new
        self._push_undo(k, old, dict(type='hole', pt=[float(info['cx']), float(info['cy'])], w=width, h=height, dx=dx, dy=dy))
        return 'Окно обновлено: %.2f × %.2f мм' % (width, height)

    def scale(self, fx, fy=None):
        """умножить чертёж по осям на fx/fy (подгонка масштаба по контрольному размеру); данные скана подгоняются так, чтобы всё осталось на месте"""
        if fy is None: fy = fx
        fx = float(fx); fy = float(fy)
        for axis, f in (('X', fx), ('Y', fy)):
            if not (math.isfinite(f) and 0.9 < f < 1.1):
                raise FixError('Поправка по %s %.3f слишком велика (допустимо от 0.9 до 1.1). Проверьте введённый размер.' % (axis, f))
        old = [e['pts'].copy() for e in self.ents]
        for e in self.ents: e['pts'] = rnd(e['pts'] * np.array([fx, fy]))
        for fid in self.contours: self.contours[fid] = self.contours[fid] * np.array([fx, fy])
        self.SX *= fx; self.SY *= fy; self.OFF *= 0.5 * (fx + fy); self._trees = {}
        op = dict(type='scale', fx=fx, fy=fy)
        self.undo_stack.append((-1, old, op)); self.ops.append(op)

    # ---- места, где контур вероятно неверен ----
    def suspects(self, edge_tol=EDGE_SUSPECT, corner_tol=CORNER_SUSPECT, limit=40):
        """Список мест, где нарисованный контур расходится с измеренным краем скана. Для обхода «по меткам» вместо поиска глазами.
        -> [dict(pos=(x, y), mm=расхождение, kind='edge'|'corner', k=индекс детали, text=...)], сильнее выше"""
        from scipy.spatial import cKDTree
        if not hasattr(self, '_trees'): self._trees = {}
        res = []
        for k in self.cut:
            fid = self.face_of.get(k)
            if fid is None: continue
            if fid not in self._trees: self._trees[fid] = cKDTree(self.contours[fid])
            V = self.ents[k]['pts']; n = len(V); C = self.contours[fid]
            for e in range(n):
                a, b = V[e], V[(e + 1) % n]; L = float(np.hypot(*(b - a)))
                if L < 4.0: continue      # короткие звенья чаще всего кусочки кривой: их отклонение от дуги не ошибка
                u = (b - a) / L; nrm = np.array([-u[1], u[0]]); mid = (a + b) / 2
                out_n = -nrm if inside(mid + nrm * 0.3, V) else nrm
                rel = C - a; t = rel @ u; d = rel @ out_n
                sel = (t >= 0.35) & (t <= L - 0.35) & (np.abs(d) <= 1.0)
                if sel.sum() < 8: continue
                ts, es = t[sel], d[sel] + self.OFF            # у верного ребра es около 0
                win = 3.0; worst = (0.0, None)
                starts = [0.35] if L - 0.7 <= win else list(np.arange(0.35, L - 0.35 - win / 2, win / 2))
                for s0 in starts:
                    w = (ts >= s0) & (ts <= s0 + win)
                    if w.sum() < 8: continue
                    m = float(np.median(es[w]))
                    if abs(m) > abs(worst[0]): worst = (m, s0 + min(win, L - 0.7) / 2)
                if abs(worst[0]) > edge_tol:
                    res.append(dict(pos=tuple(a + u * worst[1]), mm=abs(worst[0]), kind='edge', k=k, text='Ребро отличается от края на скане на %.2f мм.' % abs(worst[0])))
            for i in range(n):
                dc = float(self._trees[fid].query(V[i])[0])
                # у острого угла линия скана скруглена: вершина честно стоит дальше от точек края (r*(1/sin(угол/2)-1), r около 0.35 мм)
                p_, q_ = V[i - 1] - V[i], V[(i + 1) % n] - V[i]
                cosang = float(np.clip(p_ @ q_ / max(np.hypot(*p_) * np.hypot(*q_), 1e-9), -1, 1)); th = max(math.acos(cosang), math.radians(8))
                r0 = 0.35; expect = (r0 + abs(self.OFF)) * (1.0 / math.sin(th / 2)) - r0      # + сдвиг контура внутрь на OFF: вершина дальше от точек скана
                if dc > expect + corner_tol:
                    res.append(dict(pos=tuple(V[i]), mm=dc, kind='corner', k=k, text='Угол стоит в %.2f мм от края на скане.' % dc))
        res.sort(key=lambda r: -r['mm'])
        keep = []
        for r in res:                                       # соседние метки в пределах 2.5 мм сливаем в самую сильную
            if sum(q['k'] == r['k'] for q in keep) >= 8: continue        # не больше 8 меток на деталь: самые сильные
            if all(np.hypot(r['pos'][0] - q['pos'][0], r['pos'][1] - q['pos'][1]) > 2.5 for q in keep): keep.append(r)
        return keep[:limit]

    def undo(self):
        self.preview_axis = None
        if not self.undo_stack: return False
        k, old, op = self.undo_stack.pop(); self.ops.pop()
        if k == -1:                                   # откат масштаба
            fx, fy = _op_factors(op)
            for e, pts in zip(self.ents, old): e['pts'] = pts
            for fid in self.contours: self.contours[fid] = self.contours[fid] / np.array([fx, fy])
            self.SX /= fx; self.SY /= fy; self.OFF /= 0.5 * (fx + fy); self._trees = {}
        else:
            self.ents[k]['pts'] = old
        return True

    def replay(self, ops):
        """применить сохранённые правки к свежему DXF; возвращает (применено, пропущено)"""
        ok = bad = 0
        for op in ops:
            try:
                if op['type'] == 'line': self.fix_line(op['p1'], op['p2'])
                elif op['type'] == 'corner': self.fix_corner(op['p'])
                elif op['type'] == 'arc': self.fix_arc(op['p1'], op.get('p2'))
                elif op['type'] == 'symmetry': self.fix_symmetry(op['keep'], op.get('axis'))
                elif op['type'] == 'hole': self.fix_hole(op['pt'], op['w'], op['h'], dx=op.get('dx', 0.0), dy=op.get('dy', 0.0))
                elif op['type'] == 'scale': self.scale(*_op_factors(op))
                ok += 1
            except FixError:
                bad += 1
        return ok, bad

    def save(self, path):
        write_dxf(path, self.prefix, self.ents)

    # ---- картинка для окна ----
    def to_bg(self, xy):
        xy = np.atleast_2d(xy); return 0.5 * ((np.c_[xy[:, 0] / self.SX, -xy[:, 1] / self.SY] * self.SC) @ self.M.T + self.X0)

    def bounds(self):
        P = np.vstack([e['pts'] for k, e in enumerate(self.ents) if e['layer'] == 'CUT' and len(e['pts'])])
        return P.min(0), P.max(0)

    def render(self, cx, cy, z, w, h, marks=(), flags=(), cur=None, preview=None, show_bg=True):
        """BGR-картинка w x h: скан + красный контур; (cx, cy) мм в центре, z пикселей на мм.
        show_bg=False рисует контуры на чистом светлом фоне без скана (та же геометрия и масштаб)."""
        import cv2
        if show_bg:
            ppm = 0.5 * self.SC                    # пикселей фона на мм
            j = 0
            while z / ppm * (2 ** j) < 0.6 and j < 4: j += 1   # при сильном уменьшении берём уменьшенный фон
            if self._pyr is None: self._pyr = [self.bg]
            while len(self._pyr) <= j: self._pyr.append(cv2.resize(self._pyr[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            bg = self._pyr[j]; f = 2.0 ** j
            A = 0.5 * self.SC * self.M @ np.diag([1.0 / self.SX, -1.0 / self.SY]) / f; t = 0.5 * self.X0 / f
            Av = np.diag([z, -z]); tv = np.array([-cx * z + w / 2, cy * z + h / 2])
            B = Av @ np.linalg.inv(A); mat = np.c_[B, tv - B @ t]
            im = cv2.warpAffine(bg, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=200)
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        else:
            im = np.full((h, w, 3), 252, np.uint8)
        def tov(P): P = np.atleast_2d(P); return np.c_[(P[:, 0] - cx) * z + w / 2, (cy - P[:, 1]) * z + h / 2]
        for e in self.ents:
            if e['layer'] not in ('CUT', 'HOLES') or len(e['pts']) < 2: continue
            col = (0, 0, 255) if e['layer'] == 'CUT' else (255, 0, 0)
            cv2.polylines(im, [np.round(tov(e['pts']) * 16).astype(np.int32)], e['closed'], col, 1, cv2.LINE_AA, 4)
            if z >= 12 and e['layer'] == 'CUT':
                for q in tov(e['pts']):
                    if -5 < q[0] < w + 5 and -5 < q[1] < h + 5: cv2.circle(im, (int(q[0]), int(q[1])), 3, (0, 140, 255), -1, cv2.LINE_AA)
        for i, r in enumerate(flags):                       # сомнительные места: жёлтые кольца, текущее крупнее
            q = tov(np.array(r['pos']))[0]
            if -30 < q[0] < w + 30 and -30 < q[1] < h + 30:
                cv2.circle(im, (int(q[0]), int(q[1])), 16 if i == cur else 10, (0, 215, 255), 3 if i == cur else 2, cv2.LINE_AA)
        if preview:                                          # что получится: убираемое тонким тёмным, новое толстым зелёным
            for a, b in preview.get('old', []):
                cv2.line(im, tuple(np.round(tov(a)[0]).astype(int)), tuple(np.round(tov(b)[0]).astype(int)), (90, 0, 140), 1, cv2.LINE_AA)
            for a, b in preview.get('new', []):
                cv2.line(im, tuple(np.round(tov(a)[0]).astype(int)), tuple(np.round(tov(b)[0]).astype(int)), (0, 170, 0), 3, cv2.LINE_AA)
            if self.preview_axis is not None:                # ось симметрии: только в предпросмотре, в DXF не попадает
                o, u = self.preview_axis
                u = np.asarray(u, float); nu = float(np.hypot(*u))
                if nu > 1e-12:
                    u = u / nu; o = np.asarray(o, float)
                    corners = np.array([self.view_to_mm(0, 0, cx, cy, z, w, h), self.view_to_mm(w, 0, cx, cy, z, w, h),
                                        self.view_to_mm(0, h, cx, cy, z, w, h), self.view_to_mm(w, h, cx, cy, z, w, h)])
                    ts = (corners - o) @ u
                    a, b = tov(o + u * ts.min())[0], tov(o + u * ts.max())[0]
                    d = b - a; length = float(np.hypot(*d))
                    if length > 1.0:
                        d = d / length; t = 0.0
                        while t < length:
                            p0, p1 = a + d * t, a + d * min(t + 10.0, length)
                            cv2.line(im, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (0, 140, 255), 2, cv2.LINE_AA)
                            t += 18.0
        for m in marks:
            q = tov(np.array(m))[0]; cv2.circle(im, (int(q[0]), int(q[1])), 6, (0, 170, 0), 2, cv2.LINE_AA)
        return im

    def view_to_mm(self, vx, vy, cx, cy, z, w, h):
        return np.array([(vx - w / 2) / z + cx, cy - (vy - h / 2) / z])
