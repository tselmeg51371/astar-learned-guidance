import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from gridlib import *
d = np.load('data/test_all.npz'); P = np.load('data/pred_transpath.npz')
rows = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else [np.where(d['types'] == 3)[0][2], np.where(d['types'] == 1)[0][3]]
fig, axes = plt.subplots(len(rows), 5, figsize=(12.5, 3.05 * len(rows)))
for r, i in enumerate(rows):
    grid = d['maps'][i].astype(bool); s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
    oc = octile_map(t); cfh = P['cf'][i]
    M = [('A* (octile)', dict(hmap=oc)), ('WA* w=1.5', dict(hmap=oc, w=1.5)),
         ('TransPath CF', dict(hmap=oc / np.maximum(cfh, 0.1))),
         ('CF-clip w=1.25', dict(hmap=oc / np.maximum(cfh, 0.8))),
         ('PPM Focal w=1.25', dict(hmap=oc, focal_w=1.25, secondary=P['f'][i]))]
    c_opt = d['hstar'][i][s]
    for c, (name, kw) in enumerate(M):
        res = best_first(grid, s, t, **kw)
        img = np.ones((N, N, 3)); img[grid] = 0.15
        img[res['closed']] = (0.52, 0.73, 0.95)
        ax = axes[r, c]; ax.imshow(img, interpolation='nearest')
        ax.plot(s[1], s[0], 'o', color='#008a17', ms=6); ax.plot(t[1], t[0], '*', color='#ec4647', ms=10)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{name}\n{res["expanded"]} зангилаа, C/C*={res["cost"]/c_opt:.3f}', fontsize=9)
plt.tight_layout(); os.makedirs('fig', exist_ok=True); plt.savefig('fig/heatmaps.png', dpi=200, bbox_inches='tight')
