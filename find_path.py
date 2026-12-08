"""Өөрийн газрын зураг дээр зам олох.

Газрын зургийг зураг (PNG/JPG) эсвэл текст файлаар өгч, A*, TransPath CF, CF-clip,
PPM Focal аргуудаар зам тооцоолон, олсон замыг зурж харуулна.

Жишээ:
    python find_path.py --img my_map.png                       # эхлэл, зорилгыг автоматаар сонгоно
    python find_path.py --img my_map.png --start 5,5 --goal 60,58 --w 1.5
    python find_path.py --txt my_map.txt                       # '#' = саад, '.' = сул, 'S' эхлэл, 'G' зорилго
    python find_path.py --gen maze                             # forest | rooms | maze | bugtrap

Зурагт: бараан пиксел = саад, цайвар = сул зай. TransPath загвар 64x64 оролт авдаг тул
газрын зургийг 64x64 болгон жижигрүүлнэ. Координат нь (мөр, багана), 0-63.
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import argparse, heapq, math, time
import numpy as np
from gridlib import N, MOVES, octile_map, dijkstra_all, GENERATORS, sample_task


# ---------------------------------------------------------------- газрын зураг унших
def load_image(path, thr=0.5):
    from PIL import Image
    im = Image.open(path).convert('L').resize((N, N), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return (a < thr).astype(np.uint8)                 # бараан = саад (1)

def load_text(path):
    rows = [r.rstrip('\n') for r in open(path, encoding='utf-8') if r.strip()]
    h, w = len(rows), max(len(r) for r in rows)
    g = np.zeros((h, w), np.uint8); s = t = None
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch in '#XxB1@': g[y, x] = 1
            elif ch in 'Ss': s = (y, x)
            elif ch in 'Gg': t = (y, x)
    if (h, w) != (N, N):                               # 64x64 болгон томруулах/жижигрүүлэх
        yy = (np.arange(N) * h / N).astype(int); xx = (np.arange(N) * w / N).astype(int)
        g = g[np.ix_(yy, xx)]
        sc = lambda p: None if p is None else (int(p[0] * N / h), int(p[1] * N / w))
        s, t = sc(s), sc(t)
    return g, s, t

def parse_point(txt):
    y, x = (int(v) for v in txt.split(','))
    return (y, x)

def nearest_free(grid, p):
    """Саад дээр таарсан цэгийг хамгийн ойрын сул нүд рүү зөөнө."""
    if not grid[p]: return p
    free = np.argwhere(grid == 0)
    k = np.argmin(np.abs(free - np.array(p)).sum(1))
    return tuple(int(v) for v in free[k])


# ---------------------------------------------------------------- зам буцаадаг хайлт
def search(grid, start, goal, hmap, w=1.0, focal_w=None, secondary=None):
    """gridlib.best_first-тэй ижил, гэхдээ эцэг зангилааг хадгалж замыг буцаана."""
    n = grid.shape[0]; t0 = time.perf_counter()
    g = {start: 0.0}; parent = {start: None}
    closed = np.zeros(grid.shape, bool); expanded = 0
    if focal_w is None:
        heap = [(w * hmap[start], 0.0, start)]
        pop = lambda: heapq.heappop(heap)
        push = lambda m, gm: heapq.heappush(heap, (gm + w * hmap[m], gm, m))
        nonempty = lambda: bool(heap)
    else:
        openset = {start: hmap[start]}; heap = [(hmap[start], start)]
        def pop():
            while heap[0][1] not in openset or openset[heap[0][1]] != heap[0][0]:
                heapq.heappop(heap)
            bound = focal_w * heap[0][0] + 1e-9
            s = min((s for s, f in openset.items() if f <= bound),
                    key=lambda s: (-secondary[s], openset[s]))
            f = openset.pop(s); return f, g[s], s
        def push(m, gm):
            openset[m] = gm + hmap[m]; heapq.heappush(heap, (openset[m], m))
        nonempty = lambda: bool(openset)
    while nonempty():
        f, gn, s = pop()
        if focal_w is None and (closed[s] or gn > g[s] + 1e-12):
            continue
        if s == goal:
            path = []
            while s is not None: path.append(s); s = parent[s]
            return dict(cost=gn, expanded=expanded, closed=closed, path=path[::-1],
                        time=time.perf_counter() - t0)
        closed[s] = True; expanded += 1
        y, x = s
        for dy, dx, c in MOVES:
            m = (y + dy, x + dx)
            if 0 <= m[0] < n and 0 <= m[1] < n and not grid[m]:
                gm = gn + c
                if gm < g.get(m, math.inf) - 1e-12:
                    g[m] = gm; parent[m] = s
                    if closed[m]: closed[m] = False        # дахин нээх
                    push(m, gm)
    return dict(cost=math.inf, expanded=expanded, closed=closed, path=[], time=time.perf_counter() - t0)


# ---------------------------------------------------------------- үндсэн хэсэг
def main():
    ap = argparse.ArgumentParser(description='Өөрийн газрын зураг дээр зам олох')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--img', help='газрын зургийн PNG/JPG (бараан = саад)')
    src.add_argument('--txt', help="текст газрын зураг: '#' саад, '.' сул, S, G")
    src.add_argument('--gen', choices=list(GENERATORS), help='санамсаргүй газрын зураг үүсгэх')
    ap.add_argument('--start', help='эхлэл "мөр,багана" (0-63)')
    ap.add_argument('--goal', help='зорилго "мөр,багана" (0-63)')
    ap.add_argument('--w', type=float, default=1.25, help='чанарын хязгаар w (анхдагч 1.25)')
    ap.add_argument('--thr', type=float, default=0.5, help='зургийн саадын босго (0-1)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='fig/find_path.png')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    s = t = None
    if a.img: grid = load_image(a.img, a.thr)
    elif a.txt: grid, s, t = load_text(a.txt)
    else: grid = GENERATORS[a.gen](rng)
    if a.start: s = parse_point(a.start)
    if a.goal: t = parse_point(a.goal)
    if s is None or t is None:                          # автоматаар сонгох
        task = sample_task(rng, grid)
        if task is None: sys.exit('Тохирох эхлэл/зорилго олдсонгүй. --start, --goal-ыг өөрөө өгнө үү.')
        s = s or task[0]; t = t or task[1]
    s, t = nearest_free(grid, s), nearest_free(grid, t)
    grid = grid.astype(bool)

    hstar = dijkstra_all(grid, t)
    if not np.isfinite(hstar[s]):
        sys.exit(f'Эхлэл {s} ба зорилго {t} хооронд зам байхгүй (саадаар тусгаарлагдсан).')
    C_opt = float(hstar[s]); h = octile_map(t); w = a.w

    runs = {'A* (octile)': dict(hmap=h)}
    try:                                                # TransPath загвар байвал ашиглана
        import tpmodel
        S = np.zeros((1, N, N), np.float32); S[0][s] = 1
        G = np.zeros((1, N, N), np.float32); G[0][t] = 1
        M = grid[None].astype(np.float32)
        t1 = time.perf_counter()
        cf = tpmodel.predict(tpmodel.load('cf'), M, S, G, 'cf')[0]
        ppm = tpmodel.predict(tpmodel.load('f'), M, S, G, 'f')[0]
        print(f'TransPath: 2 загварыг ачаалж таамагласан хугацаа {1000 * (time.perf_counter() - t1):.0f} мс')
        runs['TransPath CF'] = dict(hmap=h / np.maximum(cf, 0.1))
        runs[f'CF-clip w={w}'] = dict(hmap=h / np.maximum(cf, 1 / w))
        runs[f'PPM Focal w={w}'] = dict(hmap=h, focal_w=w, secondary=ppm)
    except Exception as e:
        print(f'TransPath загвар ачаалагдсангүй ({e}); зөвхөн A*-ийг ажиллуулна.')
        runs[f'WA* w={w}'] = dict(hmap=h, w=w)

    print(f'\nЭхлэл {s}, зорилго {t}, оновчтой өртөг C* = {C_opt:.2f}\n')
    print(f'{"Арга":20s} {"Зангилаа":>9s} {"Замын урт":>10s} {"C/C*":>7s} {"Алхам":>6s}')
    print('-' * 56)
    res = {name: search(grid, s, t, **kw) for name, kw in runs.items()}
    for name, r in res.items():
        print(f'{name:20s} {r["expanded"]:9d} {r["cost"]:10.2f} {r["cost"] / C_opt:7.3f} {len(r["path"]):6d}')

    # ---- зураг
    import matplotlib; matplotlib.use('Agg') if not os.environ.get('DISPLAY') and sys.platform.startswith('linux') else None
    import matplotlib.pyplot as plt
    k = len(res)
    fig, axs = plt.subplots(1, k, figsize=(3.6 * k, 3.9))
    axs = np.atleast_1d(axs)
    for ax, (name, r) in zip(axs, res.items()):
        img = np.ones((N, N, 3)); img[grid] = 0.15
        img[r['closed'] & ~grid] = (0.62, 0.78, 0.95)              # шалгасан нүд: цэнхэр
        ax.imshow(img, interpolation='nearest')
        if r['path']:
            p = np.array(r['path']); ax.plot(p[:, 1], p[:, 0], color='#D1495B', lw=2)
        ax.plot(s[1], s[0], 'o', color='#1F8A70', ms=8); ax.plot(t[1], t[0], '*', color='#F2A541', ms=13, mec='k')
        ax.set_title(f'{name}\n{r["expanded"]} зангилаа · C/C* = {r["cost"] / C_opt:.3f}', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=130, bbox_inches='tight')
    print(f'\nЗураг хадгалагдлаа: {os.path.abspath(a.out)}')
    if os.environ.get('DISPLAY') or not sys.platform.startswith('linux'):
        plt.show()

if __name__ == '__main__':
    main()
