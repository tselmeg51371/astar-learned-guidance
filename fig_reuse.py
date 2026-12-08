"""Таамгийг дахин ашиглах туршилтын график: нэг асуулгад ногдох хугацаа ба эхлэлийн тоо."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = json.load(open('res_reuse.json'))
names = ['forest', 'rooms', 'maze', 'bugtrap']; cols = ['#257de0', '#f47230', '#00b894', '#f2a600']; mk = ['o', 's', '^', 'D']
ks = np.arange(1, 31)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for t in range(4):
    O = [o for o in out if o['type'] == t]
    A = np.array([[r[0] for r in o['rows']] for o in O]); B = np.array([[r[2] for r in o['rows']] for o in O])
    T = np.array([o['t_inf'] for o in O])
    ratio = [((T + B[:, :k].sum(1)) / k).mean() / A.mean() for k in ks]
    ax.plot(ks, ratio, color=cols[t], lw=2, marker=mk[t], ms=5, markevery=5, label=names[t])
    ax.text(30.6, ratio[-1], names[t], va='center', fontsize=9, color='#333')
ax.axhline(1, color='#555', lw=1, ls='--'); ax.text(1.2, 1.05, 'A*-тай тэнцүү', fontsize=8, color='#555')
ax.set_yscale('log'); ax.set_xlabel('Нэг зорилгод харгалзах эхлэлийн тоо, k')
ax.set_ylabel('Нийт хугацаа / A*-ийн хугацаа (лог)')
ax.grid(alpha=.25, lw=.6); ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(0, 34)
ax.legend(frameon=False, fontsize=9, loc='upper right')
plt.tight_layout(); os.makedirs('fig', exist_ok=True); plt.savefig('fig/reuse.png', dpi=200)
