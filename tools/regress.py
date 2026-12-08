#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Регрессионные проверки scan2dxf: прогон эталонных сканов и сравнение с принятыми результатами.

  python tools/regress.py --scans ПАПКА          быстрый набор (скан 6, цветной силуэт, проверки правки)
  python tools/regress.py --scans ПАПКА --full   все 6 шаблонов, цветной и серый силуэт, повёрнутые/16-бит варианты
  python tools/regress.py --scans ПАПКА --golden ПАПКА   если эталоны лежат в другом месте

Папку со сканами можно задать через --scans или переменную окружения SCN2CD_SCANS.
Эталоны (golden/*.dxf) это результаты, которые вы приняли. Контур шаблонов идёт по внутренней границе
выжженной линии (со стороны детали). Результат считается «идентичным», если файл совпал побайтно,
«в допуске», если вершины сместились не более чем на TOL мм, иначе «ОШИБКА». Чтобы принять новый результат
как эталон, скопируйте его в golden/ под тем же именем. Новые сканы добавляются в CASES: префикс имени
файла скана, имя эталона, режим.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TOL = 0.06   # мм: допуск «в допуске» (шаг сетки DXF 0.05)
# (имя, префикс файла скана, эталон, быстрый?, медленный?)
CASES = [
    ('scan6',  '95dfbe6c', 'scan6.dxf',  True,  False),
    ('colour', '38756e60', 'colour.dxf', True,  False),
    ('scan1',  '14373fc7', 'scan1.dxf',  False, False),
    ('scan2',  '97f9903e', 'scan2.dxf',  False, False),
    ('scan3',  'db59dd9f', 'scan3.dxf',  False, False),
    ('scan4',  '28ea2eda', 'scan4.dxf',  False, False),
    ('scan5',  'ea0559de', 'scan5.dxf',  False, False),
    ('grey',   'd9255a38', 'grey.dxf',   False, True),
]


def find_scan(scans_dir, prefix):
    hits = sorted(glob.glob(os.path.join(scans_dir, prefix + '*')))
    return hits[0] if hits else None


def compare(a_path, b_path):
    """-> (статус, текст)"""
    import scan2dxf_fix as FX
    if open(a_path, 'rb').read() == open(b_path, 'rb').read():
        return 'OK', 'идентично'
    _, A = FX.read_dxf(a_path)
    _, B = FX.read_dxf(b_path)
    if len(A) != len(B):
        return 'FAIL', 'число контуров %d вместо %d' % (len(A), len(B))
    worst = 0.0
    for ea, eb in zip(A, B):
        if ea['layer'] != eb['layer'] or len(ea['pts']) != len(eb['pts']):
            return 'FAIL', 'контур слоя %s: %d вершин вместо %d' % (eb['layer'], len(ea['pts']), len(eb['pts']))
        d = max(max(np.min(np.hypot(*(eb['pts'] - p).T)) for p in ea['pts']),
                max(np.min(np.hypot(*(ea['pts'] - p).T)) for p in eb['pts']))
        worst = max(worst, d)
    return ('OK' if worst <= TOL else 'FAIL'), ('в допуске, макс. смещение %.3f мм' % worst if worst <= TOL else 'смещение до %.3f мм' % worst)


def run_cli(scan, outdir, name):
    t = time.time()
    r = subprocess.run([sys.executable, '-I', str(REPO_ROOT / 'scan2dxf.py'), scan, '-o', outdir, '--name', name],
                       capture_output=True, text=True, timeout=1800)
    return r.returncode, time.time() - t


def fix_checks(outdir, name, lines=True):
    """правка контура: запись/чтение, повторная подгонка рёбер и восстановление намеренно сдвинутых рёбер и углов"""
    import scan2dxf_fix as FX
    res = []
    dxf, s2d = os.path.join(outdir, name + '.dxf'), os.path.join(outdir, name + '.s2d')
    if not (os.path.isfile(dxf) and os.path.isfile(s2d)):
        return [('FAIL', 'нет данных для правки (%s.s2d)' % name)]
    f = FX.Fixer(dxf, s2d)
    tmp = os.path.join(outdir, 'rt.dxf')
    FX.write_dxf(tmp, f.prefix, f.ents)
    res.append(('OK' if open(tmp).read() == open(dxf).read() else 'FAIL', 'запись DXF без правок идентична исходной'))
    # повторная подгонка длинных рёбер не должна менять контур (только для шаблонов: в силуэте движок сглаживает иначе)
    worst = 0
    n = 0
    for k in (f.cut if (name.startswith('scan') and lines) else []):
        V = f.ents[k]['pts'].copy()
        m = len(V)
        for e in range(m):
            a, b = V[e], V[(e + 1) % m]
            if np.hypot(*(b - a)) < 12:
                continue
            f.active = k
            try:
                f.fix_line(a + (b - a) * 0.3, a + (b - a) * 0.7)
            except FX.FixError:
                continue
            W = f.ents[k]['pts']
            if len(W) == len(V):
                worst = max(worst, max(min(np.abs(np.roll(V, s, axis=0) - W).max() for s in range(m)), 0))
            f.undo()
            n += 1
    if n:
        res.append(('OK' if worst <= 0.11 else 'FAIL', 'повторная подгонка %d рёбер: сдвиг вершин до %.3f мм' % (n, worst)))
    # восстановление
    errs = []
    for k in (f.cut if lines else []):
        V0 = f.ents[k]['pts'].copy()
        m = len(V0)
        for e in range(m):
            a, b = V0[e], V0[(e + 1) % m]
            L = np.hypot(*(b - a))
            if L < 15:
                continue
            u = (b - a) / L
            nr = np.array([-u[1], u[0]])
            pa, pb = V0[e - 1], V0[(e + 2) % m]
            Pi = FX.intersect(a + nr * 0.6, u, pa, V0[e] - pa)
            Po = FX.intersect(a + nr * 0.6, u, V0[(e + 1) % m], pb - V0[(e + 1) % m])
            if Pi is None or Po is None:
                continue
            bad = V0.copy()
            bad[e] = Pi
            bad[(e + 1) % m] = Po
            if not FX.is_simple(bad):
                continue
            f.ents[k]['pts'] = bad
            f.active = k
            try:
                f.fix_auto((a + b) / 2 + nr * 0.3)
                W = f.ents[k]['pts']      # один клик между неверным и верным положением ребра
                errs.append(max(max(np.min(np.hypot(*(W - p).T)) for p in V0),
                                max(np.min(np.hypot(*(V0 - p).T)) for p in W)))
            except FX.FixError:
                errs.append(9.9)
            f.ents[k]['pts'] = V0.copy()
    if errs:
        lim = (0.06, 0.12, 0.35) if name.startswith('scan') else (0.10, 0.25, 0.35)    # у силуэта контур шумнее
        res.append(('OK' if np.median(errs) <= lim[0] and np.percentile(errs, 90) <= lim[1] and max(errs) <= lim[2] else 'FAIL',
                    'восстановление сдвинутых на 0.6 мм рёбер (%d): медиана %.3f, 90%% %.3f, макс. %.3f мм'
                    % (len(errs), np.median(errs), np.percentile(errs, 90), max(errs))))

    # дуги: сдвинутую на 0.5 мм дугу нужно вернуть к краю скана не хуже, чем исходная кривая движка (+ небольшой запас)
    if name.startswith('scan'):
        from scipy.spatial import cKDTree

        def dens(P):
            return np.vstack([P[i] + (P[i + 1] - P[i]) * np.linspace(0, 1, max(2, int(np.hypot(*(P[i + 1] - P[i])) / 0.05)))[:, None]
                              for i in range(len(P) - 1)])

        def qual(P, C):
            d, _ = cKDTree(dens(P)).query(C)
            d = d[d < 1.0]
            return float(np.percentile(np.abs(d - abs(f.OFF)), 95)) if len(d) > 20 else None

        diffs = []
        nfail = 0
        for k in f.cut:
            V0 = f.ents[k]['pts'].copy()
            n = len(V0)
            C = f.contours[f.face_of[k]]
            seen = set()
            for e in range(n):
                ch = f.chain_at(k, e)
                if ch is None or ch in seen:
                    continue
                seen.add(ch)
                a_, b_ = ch
                idx = [(a_ + j) % n for j in range(((b_ - a_) % n) + 2)]
                bad = V0.copy()
                for j in idx[1:-1]:
                    uu = V0[(j + 1) % n] - V0[j - 1]
                    uu = uu / max(np.hypot(*uu), 1e-9)
                    bad[j] = V0[j] + 0.5 * np.array([-uu[1], uu[0]])
                if not FX.is_simple(bad):
                    continue
                f.ents[k]['pts'] = bad
                f.active = k
                try:
                    f.fix_arc(V0[idx[len(idx) // 2]])
                except FX.FixError:
                    nfail += 1
                    f.ents[k]['pts'] = V0.copy()
                    f.undo_stack.clear()
                    f.ops.clear()
                    continue
                W = f.ents[k]['pts']
                q0 = qual(V0[idx], C)
                q1 = qual(W[n - len(idx):], C)
                if q0 is not None and q1 is not None:
                    diffs.append(q1 - q0)
                f.ents[k]['pts'] = V0.copy()
                f.undo_stack.clear()
                f.ops.clear()
        if diffs:
            d = np.array(diffs)
            res.append(('OK' if np.median(d) <= 0.05 and np.percentile(d, 90) <= 0.20 and d.max() <= 0.40 and nfail <= max(2, len(d) // 4) else 'FAIL',
                        'восстановление сдвинутых на 0.5 мм дуг (%d, отказов %d): хуже движка на %+.3f мм (медиана), 90%% %+.3f, макс. %+.3f'
                        % (len(d), nfail, np.median(d), np.percentile(d, 90), d.max())))
    return res


def main():
    ap = argparse.ArgumentParser(
        description='Регрессионные проверки scan2dxf: прогон эталонных сканов и сравнение с golden/*.dxf.')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--slow', action='store_true', help='добавить серый скан (около 5 минут)')
    ap.add_argument('--scans', default=None,
                    help='папка со сканами (по умолчанию переменная окружения SCN2CD_SCANS)')
    ap.add_argument('--golden', default=str(REPO_ROOT / 'golden'), help='папка с эталонами (по умолчанию <repo>/golden)')
    a = ap.parse_args()
    scans = a.scans or os.environ.get('SCN2CD_SCANS')
    if not scans:
        ap.error('укажите папку со сканами: --scans <dir> или переменная окружения SCN2CD_SCANS.\n'
                 '  пример: python tools/regress.py --scans /path/to/scans\n'
                 '  (scans folder is required: pass --scans <dir> or set SCN2CD_SCANS)')
    work = tempfile.mkdtemp(prefix='s2d_reg_')
    fails = 0
    total = 0
    print('сканы: %s\nэталоны: %s\n' % (scans, a.golden))

    def report(name, st, txt, secs=None):
        nonlocal fails, total
        total += 1
        fails += st != 'OK'
        print('%-34s %-5s %s%s' % (name, st, txt, '' if secs is None else '  (%.0f с)' % secs), flush=True)

    for name, prefix, gold, quick, slow in CASES:
        if slow:
            if not a.slow:
                continue
        elif not (a.full or quick):
            continue
        scan = find_scan(scans, prefix)
        if not scan:
            report(name, 'FAIL', 'скан %s* не найден' % prefix)
            continue
        rc, secs = run_cli(scan, work, name)
        if rc != 0:
            report(name, 'FAIL', 'программа завершилась с ошибкой (код %d)' % rc, secs)
            continue
        st, txt = compare(os.path.join(work, name + '.dxf'), os.path.join(a.golden, gold))
        report(name, st, txt, secs)
        if name in ('scan6', 'colour', 'scan2', 'scan5'):
            for st, txt in fix_checks(work, name, lines=name in ('scan6', 'colour')):
                report('  правка/' + name, st, txt)
    if a.full:   # варианты скана 6: должны давать тот же чертёж
        import cv2

        import scan2dxf as S
        import scan2dxf_app as app
        s6 = find_scan(scans, '95dfbe6c')
        g = S.imread_u(s6, cv2.IMREAD_GRAYSCALE)
        variants = {'rot90': cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE), 'rot180': cv2.rotate(g, cv2.ROTATE_180),
                    '16bit': g.astype(np.uint16) * 257}
        for vn, img in variants.items():
            p = os.path.join(work, 'v_%s.png' % vn)
            cv2.imwrite(p, img)
            t = time.time()
            r = app.process_one(p, 100.0, os.path.join(work, 'v_out'), 'auto', 'v_' + vn)
            if not r['dxf']:
                report('вариант/' + vn, 'FAIL', 'нет результата: ' + ' '.join(r['details'])[:80], time.time() - t)
                continue
            st, txt = compare(r['dxf'], os.path.join(a.golden, 'scan6.dxf'))
            report('вариант/' + vn, st, txt, time.time() - t)
    shutil.rmtree(work, ignore_errors=True)
    print('\n%s: проверок %d, ошибок %d' % ('ВСЁ В ПОРЯДКЕ' if fails == 0 else 'ЕСТЬ ОШИБКИ', total, fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
