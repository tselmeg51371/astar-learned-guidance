"""Итгэлцэлд суурилсан хязгаарласан CF.

MC dropout: dropout-ийг идэвхтэй үлдээж загварыг T удаа ажиллуулна. Таамгуудын дундаж mu нь
cf-ийн үнэлгээ, стандарт хазайлт sigma нь загварын тодорхойгүй байдал. Тодорхойгүй нүдэнд
засварыг сулруулна:   h' = h / max(mu + beta * sigma, 1/w).   beta = 0 бол энгийн CF-clip.
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import time, json, numpy as np, torch
from gridlib import *
import tpmodel
torch.set_num_threads(2)
T = 8                                                     # MC dropout-ийн дээжийн тоо
d = np.load('data/test_all.npz'); n = len(d['maps'])
model = tpmodel.load('cf')

@torch.no_grad()
def mc_predict(i):
    x = tpmodel.make_input(d['maps'][i:i+1], d['starts'][i:i+1], d['goals'][i:i+1], 'cf').repeat(T, 1, 1, 1)
    model.train()                                         # dropout идэвхтэй
    y = ((model(x) + 1) / 2)[:, 0].numpy()                # T ширхэг таамаг, нэг багцаар
    model.eval()
    return y.mean(0), y.std(0)

MU, SD, tm = [], [], []
for i in range(n):
    t0 = time.perf_counter(); mu, sd = mc_predict(i); tm.append(time.perf_counter() - t0)
    MU.append(mu); SD.append(sd)
MU, SD = np.array(MU), np.array(SD)
np.savez_compressed('data/pred_mc.npz', mu=MU, sd=SD)
print(f'MC inference (T={T}, нэг багц): медиан {np.median(tm) * 1000:.1f} мс')

P = np.load('data/pred_transpath.npz')
free = d['maps'] == 0
err = np.abs(P['cf'] - d['cf'])
print('corr(sigma, |алдаа|) =', round(float(np.corrcoef(SD[free], err[free])[0, 1]), 3))

rows = []
for i in range(n):
    grid = d['maps'][i].astype(bool); s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
    c_opt = float(d['hstar'][i][s]); oc = octile_map(t)
    for w in [1.5, 2.0, 3.0]:
        M = {f'CF-clip w={w}': oc / np.maximum(P['cf'][i], 1 / w)}            # жишиг: нэг таамаг
        for beta in [1.0, 2.0]:
            M[f'Conf b={beta:g} w={w}'] = oc / np.maximum(MU[i] + beta * SD[i], 1 / w)
        for m, hmap in M.items():
            r = best_first(grid, s, t, hmap)
            rows.append(dict(i=i, type=['forest', 'rooms', 'maze', 'bugtrap', 'repo-OOD'][d['types'][i]],
                             method=m, exp=r['expanded'], time=r['time'] * 1000, ratio=float(r['cost'] / c_opt)))
json.dump(rows, open('res_conf.json', 'w'))
print('done', len(rows))
