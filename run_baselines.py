import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, json, numpy as np
from gridlib import *
d = np.load('data/test.npz')
TYPES = ['forest', 'rooms', 'maze', 'bugtrap']
methods = {
 'Dijkstra': ('zero', 1.0), 'A*-Manhattan': ('man', 1.0), 'A*-Euclidean': ('euc', 1.0),
 'A*-Octile': ('oct', 1.0), 'WA* w=1.2': ('oct', 1.2), 'WA* w=1.5': ('oct', 1.5), 'WA* w=2': ('oct', 2.0)}
rows = []
for i in range(len(d['maps'])):
    grid = d['maps'][i].astype(bool); s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
    c_opt = float(d['hstar'][i][s])
    hm = {'zero': np.zeros((N, N)), 'man': manhattan_map(t), 'euc': euclid_map(t), 'oct': octile_map(t)}
    for m, (hk, w) in methods.items():
        r = best_first(grid, s, t, hm[hk], w=w)
        rows.append(dict(i=i, type=TYPES[d['types'][i]], method=m, exp=r['expanded'], time=r['time'] * 1000,
                         ratio=r['cost'] / c_opt))
json.dump(rows, open('res_baselines.json', 'w'))
# density sweep on forest maps
rng = np.random.default_rng(123); sweep = []
for dens in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    k = 0
    while k < 40:
        grid = gen_forest(rng, dens).astype(bool)
        task = sample_task(rng, grid, min_hard=1.0)
        if task is None: continue
        s, t = task; k += 1
        c_opt = dijkstra_all(grid, t)[s]
        for m, (hk, w) in [('Dijkstra', ('zero', 1)), ('A*-Octile', ('oct', 1)), ('WA* w=1.5', ('oct', 1.5))]:
            hmap = np.zeros((N, N)) if hk == 'zero' else octile_map(t)
            r = best_first(grid, s, t, hmap, w=w)
            sweep.append(dict(dens=dens, method=m, exp=r['expanded'], ratio=r['cost'] / c_opt,
                              hard=c_opt / octile_map(t)[s]))
json.dump(sweep, open('res_sweep.json', 'w'))
print('ok')
