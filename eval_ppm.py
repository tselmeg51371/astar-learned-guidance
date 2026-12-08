"""Өөр алдагдлаар сургасан PPM загваруудыг Focal Search дээр харьцуулах."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, numpy as np, torch
from gridlib import *
from unet import UNet; import tpmodel
torch.set_num_threads(2)
d = np.load('data/test_all.npz'); n = len(d['maps']); free = d['maps'] == 0

# 1) Загвар бүрийн PPM таамаг
preds = {'TransPath': np.load('data/pred_transpath.npz')['f']}
for name, path in [('U-Net MSE', 'data/unet_f.pt'), ('U-Net thr', 'data/unet_f_thr.pt'), ('U-Net rank', 'data/unet_f_rank.pt'),
                   ('U-Net rankhard', 'data/unet_f_rankhard.pt')]:
    m = UNet(); m.load_state_dict(torch.load(path, map_location='cpu')); m.eval()
    preds[name] = np.concatenate([tpmodel.predict(m, d['maps'][b:b+64], d['starts'][b:b+64], d['goals'][b:b+64], 'f')
                                  for b in range(0, n, 64)])

# 2) Эрэмбийн чанар (AUC): оновчтой замын нүд бусад нүднээс өндөр оноотой байх магадлал
def auc(p, i):
    s = p[i][free[i]]; y = d['focal'][i][free[i]]
    pos, neg = s[y >= 0.95], s[y < 0.95]
    return float((pos[:, None] > neg[None, :]).mean())
AUC = {name: float(np.mean([auc(p, i) for i in range(n)])) for name, p in preds.items()}
for name, v in AUC.items():
    print(f'{name:12s} AUC = {v:.3f}')
json.dump(AUC, open('res_ppm_auc.json', 'w'))

# 3) Focal Search
rows = []
for i in range(n):
    grid = d['maps'][i].astype(bool); s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
    c_opt = float(d['hstar'][i][s]); oc = octile_map(t)
    for name, p in preds.items():
        for w in [1.1, 1.25, 1.5, 2.0]:
            r = best_first(grid, s, t, oc, focal_w=w, secondary=p[i])
            rows.append(dict(i=i, type=['forest', 'rooms', 'maze', 'bugtrap', 'repo-OOD'][d['types'][i]],
                             method=f'{name} w={w}', exp=r['expanded'], time=r['time'] * 1000, ratio=float(r['cost'] / c_opt)))
json.dump(rows, open('res_ppm.json', 'w'))
print('done', len(rows))
