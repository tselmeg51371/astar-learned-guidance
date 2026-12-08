"""Газрын зургийн төрлүүд, нягтралын график, хурд ба чанарын график. Өргөтгөсөн нүдний зургийг fig_heat.py үүсгэнэ."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('fig', exist_ok=True)
d = np.load('data/test.npz'); names = ['forest', 'rooms', 'maze', 'bugtrap']
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for t in range(4):
    j = np.where(d['types'] == t)[0][0]
    ax[t].imshow(1 - d['maps'][j].astype(float), cmap='gray')
    ys, xs = np.where(d['starts'][j]); yg, xg = np.where(d['goals'][j])
    ax[t].plot(xs, ys, 'go'); ax[t].plot(xg, yg, 'r*'); ax[t].axis('off'); ax[t].set_title(names[t])
plt.savefig('fig/maps_preview.png', dpi=150, bbox_inches='tight'); plt.close()

s = pd.DataFrame(json.load(open('res_sweep.json')))
p = s.pivot_table(index='dens', columns='method', values='exp')
cols = {'Dijkstra': '#257de0', 'A*-Octile': '#f47230', 'WA* w=1.5': '#00b894'}; mk = {'Dijkstra': 'o', 'A*-Octile': 's', 'WA* w=1.5': '^'}
fig, ax = plt.subplots(figsize=(7, 3.8))
for m in cols:
    ax.plot(p.index * 100, p[m], color=cols[m], lw=2, marker=mk[m], ms=6, label=m)
    ax.text(p.index[-1] * 100 + 0.8, p[m].iloc[-1], m, va='center', fontsize=9, color='#333')
ax.set_yscale('log'); ax.set_xlabel('Саадын нягтрал, %'); ax.set_ylabel('Өргөтгөсөн зангилаа (лог)')
ax.grid(alpha=.25, lw=.6); ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(3, 48)
ax.legend(frameon=False, fontsize=9, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
plt.tight_layout(); plt.savefig('fig/density.png', dpi=200); plt.close()

srcs = [t for t in ['ref', 'transpath', 'unet'] if os.path.exists(f'res_learned_{t}.json')]
r = pd.concat([pd.DataFrame(json.load(open(f'res_learned_{t}.json'))).assign(src=t) for t in srcs])
base = r[r.method == 'A*-Octile'][['i', 'exp']].drop_duplicates('i').rename(columns={'exp': 'b'}); r = r.merge(base, on='i'); r['er'] = r.exp / r.b
g = r.groupby(['src', 'method']).agg(er=('er', 'mean'), c=('ratio', 'mean')).reset_index()
def pts(src, ms):
    x = g[(g.src == src) & (g.method.isin(ms))].set_index('method').loc[ms]; return x.er.values, (x.c.values - 1) * 100
fams = [('WA* (w=1.1, 1.25, 1.5)', 'ref', ['WA* w=1.1', 'WA* w=1.25', 'WA* w=1.5'], '#257de0', 'o'),
        ('CF-clip, TransPath (w=1.1, 1.25, 1.5)', 'transpath', ['CF-clip w=1.1', 'CF-clip w=1.25', 'CF-clip w=1.5'], '#f47230', 's'),
        ('PPM Focal, TransPath (w=1.1 … 2)', 'transpath', ['PPM Focal w=1.1', 'PPM Focal w=1.25', 'PPM Focal w=1.5', 'PPM Focal w=2.0'], '#00b894', '^'),
        ('CF-clip, U-Net (w=1.1, 1.25, 1.5)', 'unet', ['CF-clip w=1.1', 'CF-clip w=1.25', 'CF-clip w=1.5'], '#f2a600', 'D')]
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for lab, src, ms, col, m in fams:
    if src in srcs:
        x, y = pts(src, ms); ax.plot(x, y, color=col, lw=2, marker=m, ms=7, label=lab, mec='white', mew=1)
if 'transpath' in srcs:
    x, y = pts('transpath', ['CF']); ax.plot(x, y, 'X', color='#ec4647', ms=10, label='TransPath CF (хязгааргүй)', mec='white')
ax.plot([1], [0], 'P', color='#555', ms=10, label='A* (octile)', mec='white')
ax.set_xlabel('Өргөтгөсөн зангилаа, A*-тай харьцуулсан (бага = сайн)'); ax.set_ylabel('Замын өртгийн өсөлт, % (бага = сайн)')
ax.grid(alpha=.25, lw=.6); ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8, loc='upper right')
plt.tight_layout(); plt.savefig('fig/tradeoff.png', dpi=200)
print('fig/ хавтаст зургууд хадгалагдлаа')
