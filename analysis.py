"""Тайлангийн тоонууд: өгөгдлийн үзүүлэлт, уламжлалт аргууд, корреляц, хязгаарын шалгалт, сургалтын лог."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, glob, numpy as np, pandas as pd
from gridlib import octile_map
TYPES = ['forest', 'rooms', 'maze', 'bugtrap', 'repo-OOD']
d = np.load('data/test_all.npz')
print('=== Тестийн өгөгдлийн үзүүлэлт ===')
for t in range(5):
    idx = np.where(d['types'] == t)[0]; hard, L = [], []
    for i in idx:
        s = tuple(np.argwhere(d['starts'][i])[0]); g = tuple(np.argwhere(d['goals'][i])[0])
        hard.append(d['hstar'][i][s] / octile_map(g)[s]); L.append(d['hstar'][i][s])
    print(f'{TYPES[t]:9s} n={len(idx):3d}  саад={d["maps"][idx].mean()*100:5.1f}%  C*={np.mean(L):6.1f}  C*/h_oct={np.mean(hard):.2f}')
b = pd.DataFrame(json.load(open('res_baselines.json')))
order = ['Dijkstra', 'A*-Manhattan', 'A*-Euclidean', 'A*-Octile', 'WA* w=1.2', 'WA* w=1.5', 'WA* w=2']
print('\n=== Уламжлалт аргууд (өргөтгөсөн зангилааны дундаж) ===')
t = b.pivot_table(index='method', columns='type', values='exp', aggfunc='mean').reindex(order)[['forest', 'rooms', 'maze', 'bugtrap']].round(0)
t['C/C*'] = b.groupby('method').ratio.mean().reindex(order).round(3)
t['max C/C*'] = b.groupby('method').ratio.max().reindex(order).round(3)
t['оновчтой %'] = (b.groupby('method').ratio.apply(lambda x: (x < 1 + 1e-6).mean() * 100)).reindex(order).round(1)
print(t.to_string())
sw = pd.DataFrame(json.load(open('res_sweep.json')))
print('\n=== Саадын нягтрал ба зангилаа ===')
print(sw.pivot_table(index='dens', columns='method', values='exp').round(0).to_string())
print('C*/h_oct дундаж:', sw.groupby('dens').hard.mean().round(3).to_dict())
print('\n=== Таамаг ба бодит утгын корреляц (саадгүй нүд) ===')
free = d['maps'] == 0
for f in sorted(glob.glob('data/pred_*.npz')):
    P = np.load(f)
    for k, gt in [('cf', d['cf']), ('f', d['focal'])]:
        c = [np.corrcoef(P[k][m], gt[m])[0, 1] for t in range(5) for m in [(d['types'] == t)[:, None, None] & free]]
        print(f'{f:28s} {"CF " if k=="cf" else "PPM"}', ' '.join(f'{TYPES[t]}={c[t]:.2f}' for t in range(5)), f' дундаж={np.mean(c):.2f}')
print('\n=== Онолын хязгаарын шалгалт: max C/C* <= w ===')
for f in sorted(glob.glob('res_learned_*.json')):
    r = pd.DataFrame(json.load(open(f)))
    for m, g in r.groupby('method'):
        x = g.ratio; line = f'{f:30s} {m:24s} max={x.max():.3f}  >1.1:{(x>1.1).mean()*100:4.1f}%  >1.5:{(x>1.5).mean()*100:4.1f}%'
        if 'w=' in m and ('clip' in m or 'PPM' in m):
            w = float(m.split('w=')[1].split()[0]); line += '  ХЯЗГААР ' + ('биелсэн' if x.max() <= w + 1e-9 else 'ЗӨРЧИГДСӨН')
        print(line)
print('\n=== Сургалтын лог ===')
for f in sorted(glob.glob('data/log_*.json')):
    L = json.load(open(f)); print(f, 'epoch', len(L), 'best val MSE', round(min(x['val'] for x in L), 4), 'нийт мин', round(sum(x['sec'] for x in L) / 60, 1))
