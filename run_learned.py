"""Search experiments with learned guidance. usage: run_learned.py <pred.npz> <tag>"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, json, numpy as np
from gridlib import *
d = np.load('data/test_all.npz'); P = np.load(sys.argv[1]); tag = sys.argv[2]
TYPES = ['forest', 'rooms', 'maze', 'bugtrap', 'repo-OOD']
rows = []
for i in range(len(d['maps'])):
    grid = d['maps'][i].astype(bool); s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
    c_opt = float(d['hstar'][i][s]); oc = octile_map(t)
    cfh, ff = P['cf'][i], P['f'][i]
    M = {}
    if tag == 'ref':
        M['A*-Octile'] = dict(hmap=oc)
        M['A* (h*)'] = dict(hmap=np.where(np.isfinite(d['hstar'][i]), d['hstar'][i], 1e9))
        M['Focal w=1.25 (GT PPM)'] = dict(hmap=oc, focal_w=1.25, secondary=d['focal'][i])
        for w in [1.1, 1.25, 1.5]:
            M[f'WA* w={w}'] = dict(hmap=oc, w=w)
    else:
        M['CF'] = dict(hmap=oc / np.maximum(cfh, 0.1))
        for w in [1.1, 1.25, 1.5]:
            M[f'CF-clip w={w}'] = dict(hmap=oc / np.maximum(cfh, 1 / w))
        for w in [1.1, 1.25, 1.5, 2.0]:
            M[f'PPM Focal w={w}'] = dict(hmap=oc, focal_w=w, secondary=ff)
        M['Hybrid Focal w=1.25'] = dict(hmap=oc, focal_w=1.25, secondary=-(oc / np.maximum(cfh, 0.1)))
    for m, kw in M.items():
        r = best_first(grid, s, t, **kw)
        rows.append(dict(i=i, type=TYPES[d['types'][i]], method=m, exp=r['expanded'], time=r['time'] * 1000,
                         ratio=r['cost'] / c_opt))
json.dump(rows, open(f'res_learned_{tag}.json', 'w'))
print(tag, 'done', len(rows))
