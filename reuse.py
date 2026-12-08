"""Зорилго тогтмол үед CF загварын таамгийг олон хайлтад дахин ашиглах туршилт.

CF загварын оролт нь [газрын зураг, зорилго] тул эхлэлээс хамаардаггүй. Иймд нэг зорилго руу
олон эхлэлээс зам хайхад таамгийг нэг л удаа гаргаж болно.
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import time, json, numpy as np, torch
from gridlib import *
import tpmodel
torch.set_num_threads(2)

K = 30                                         # нэг зорилгод харгалзах эхлэлийн тоо
d = np.load('data/test_all.npz')
model = tpmodel.load('cf')
rng = np.random.default_rng(2024)
out = []
with torch.no_grad():                          # халаалт
    for _ in range(5):
        tpmodel.predict(model, d['maps'][:1], d['starts'][:1], d['goals'][:1], 'cf')
for i in range(300):
    grid = d['maps'][i].astype(bool); t = tuple(int(v) for v in np.argwhere(d['goals'][i])[0])
    hstar = d['hstar'][i]; oc = octile_map(t)
    # 1) зорилго тус бүрт загварыг НЭГ удаа ажиллуулна
    t0 = time.perf_counter()
    cf = tpmodel.predict(model, d['maps'][i:i+1], d['starts'][i:i+1], d['goals'][i:i+1], 'cf')[0]
    t_inf = (time.perf_counter() - t0) * 1000
    # 2) ижил нөхцөлөөр K эхлэл сонгоно (зай >= 20, C*/h_oct >= 1.05)
    free = np.argwhere((~grid) & np.isfinite(hstar) & (oc >= 20) & (hstar >= 1.05 * oc))
    if len(free) < K:
        continue
    starts = [tuple(int(v) for v in free[j]) for j in rng.choice(len(free), K, replace=False)]
    rows = []
    for s in starts:
        c_opt = hstar[s]
        a = best_first(grid, s, t, oc)                                   # энгийн A*
        b = best_first(grid, s, t, oc / np.maximum(cf, 1 / 1.5))         # хязгаарласан CF, w = 1.5
        rows.append((a["time"] * 1000, a["expanded"], b["time"] * 1000, b["expanded"], float(b["cost"] / c_opt)))
    out.append(dict(i=i, type=int(d['types'][i]), t_inf=t_inf, rows=rows))
json.dump(out, open('res_reuse.json', 'w'))

# Нэг асуулгад ногдох дундаж нийт хугацаа: (inference + k хайлт) / k
A = np.array([[r[0] for r in o['rows']] for o in out])       # A*-ийн хугацаа
B = np.array([[r[2] for r in o['rows']] for o in out])       # CF-clip-ийн хугацаа
T = np.array([o['t_inf'] for o in out])
print(f'Зорилго: {len(out)}, inference медиан {np.median(T):.1f} мс')
print(f'A* дундаж хайлт {A.mean():.2f} мс, CF-clip дундаж хайлт {B.mean():.2f} мс')
for k in [1, 2, 5, 10, 20, 30]:
    per_q = (T[:, None] + B[:, :k].sum(1, keepdims=True)) / k
    print(f'k={k:2d}: CF-clip нэг асуулгад {per_q.mean():6.2f} мс  |  A* {A[:, :k].mean():5.2f} мс')
