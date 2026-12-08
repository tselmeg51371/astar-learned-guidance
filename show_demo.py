"""Нэг бодлого дээр бүх аргыг ажиллуулж, үр дүнг дэлгэцэнд харуулна.

Жишээ:
    python show_demo.py                 # 230-р бодлого (урхи), w = 1.25
    python show_demo.py --i 160         # лабиринт
    python show_demo.py --i 10 --w 1.5  # ой, w = 1.5
    python show_demo.py --map           # 4 төрлийн газрын зургийг шинээр үүсгэж харуулна

Бодлогын дугаар: 0-74 forest, 75-149 rooms, 150-224 maze, 225-299 bugtrap, 300-308 repo-OOD.
Өмнө нь make_data.py ба predict_tp.py-г ажиллуулсан байх шаардлагатай.
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import argparse
import numpy as np
import matplotlib
from gridlib import *

TYPES = ['forest', 'rooms', 'maze', 'bugtrap', 'repo-OOD']

def has_display():
    if sys.platform.startswith('win') or sys.platform == 'darwin':
        return True
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))

def finish(fig, name):
    """Дэлгэц байвал цонхонд харуулна, үгүй бол PNG болгон хадгална."""
    os.makedirs('fig', exist_ok=True)
    path = os.path.join('fig', name)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    print(f'\nЗураг хадгалагдлаа: {os.path.abspath(path)}')
    if has_display():
        import matplotlib.pyplot as plt
        plt.show()

def demo_task(i, w):
    import matplotlib.pyplot as plt
    d = np.load('data/test_all.npz')
    P = np.load('data/pred_transpath.npz')
    grid = d['maps'][i].astype(bool)
    s = tuple(int(v) for v in np.argwhere(d['starts'][i])[0])
    t = tuple(int(v) for v in np.argwhere(d['goals'][i])[0])
    C_opt = float(d['hstar'][i][s]); h = octile_map(t); cf = P['cf'][i]

    runs = {
        'Dijkstra':            dict(hmap=0 * h),
        'A* (octile)':         dict(hmap=h),
        f'WA* w={w}':          dict(hmap=h, w=w),
        'TransPath CF':        dict(hmap=h / np.maximum(cf, 0.1)),
        f'CF-clip w={w}':      dict(hmap=h / np.maximum(cf, 1 / w)),
        f'PPM Focal w={w}':    dict(hmap=h, focal_w=w, secondary=P['f'][i]),
    }
    print(f'Бодлого #{i} ({TYPES[d["types"][i]]}), эхлэл {s}, зорилго {t}, оновчтой өртөг C* = {C_opt:.2f}\n')
    print(f'{"Арга":20s} {"Зангилаа":>9s} {"A*-тай харьц.":>14s} {"C/C*":>7s} {"Хугацаа, мс":>12s}')
    print('-' * 66)
    res = {}
    for name, kw in runs.items():
        r = best_first(grid, s, t, **kw); res[name] = r
    base = res['A* (octile)']['expanded']
    for name, r in res.items():
        mark = '  <= w' if ('clip' in name or 'Focal' in name) and r['cost'] / C_opt <= w + 1e-9 else ''
        print(f'{name:20s} {r["expanded"]:9d} {r["expanded"] / base:14.2f} {r["cost"] / C_opt:7.3f} {r["time"] * 1000:12.2f}{mark}')

    fig, ax = plt.subplots(2, 4, figsize=(16, 9.4))
    ax = ax.ravel()
    ax[0].imshow(1 - grid, cmap='gray'); ax[0].set_title('Газрын зураг')
    ax[1].imshow(np.where(grid, np.nan, cf), cmap='viridis', vmin=0, vmax=1); ax[1].set_title('TransPath-ийн таамаг cf̂')
    for k, (name, r) in enumerate(res.items(), start=2):
        img = np.ones((N, N, 3)); img[grid] = 0.15; img[r['closed']] = (0.52, 0.73, 0.95)
        ax[k].imshow(img)
        ax[k].set_title(f"{name}\n{r['expanded']} зангилаа, C/C*={r['cost'] / C_opt:.3f}", fontsize=10)
    for a in ax:
        a.plot(s[1], s[0], 'o', color='#008a17', ms=7); a.plot(t[1], t[0], '*', color='#ec4647', ms=11)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f'Бодлого #{i} ({TYPES[d["types"][i]]}) — цэнхэр: өргөтгөсөн нүд', fontsize=13)
    fig.tight_layout(h_pad=2.5)
    finish(fig, f'demo_{i}.png')

def demo_maps(seed):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, (name, gen) in zip(ax, GENERATORS.items()):
        g = gen(rng)
        task = sample_task(rng, g.astype(bool))
        a.imshow(1 - g, cmap='gray'); a.set_title(name); a.set_xticks([]); a.set_yticks([])
        if task:
            s, t = task; a.plot(s[1], s[0], 'o', color='#008a17', ms=8); a.plot(t[1], t[0], '*', color='#ec4647', ms=12)
    fig.tight_layout()
    print(f'seed = {seed} ашиглан 4 төрлийн газрын зураг үүсгэлээ.')
    finish(fig, f'maps_seed{seed}.png')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--i', type=int, default=230, help='бодлогын дугаар (0-308)')
    p.add_argument('--w', type=float, default=1.25, help='WA*, CF-clip, Focal-ийн w')
    p.add_argument('--map', action='store_true', help='газрын зургийг шинээр үүсгэж харуулах')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if not has_display():
        matplotlib.use('Agg')
    demo_maps(a.seed) if a.map else demo_task(a.i, a.w)
