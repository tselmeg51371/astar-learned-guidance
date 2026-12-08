"""Ойрын AUC: оновчтой замын нүдийг зөвхөн түүнээс 3 нүдээс ойр орших (хэцүү) сөрөг нүдтэй харьцуулна."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, numpy as np, torch
from scipy.ndimage import binary_dilation
from unet import UNet; import tpmodel
d = np.load('data/test_all.npz'); n = len(d['maps']); free = d['maps'] == 0
preds = {'TransPath': np.load('data/pred_transpath.npz')['f']}
for name, path in [('U-Net MSE', 'data/unet_f.pt'), ('U-Net thr', 'data/unet_f_thr.pt'), ('U-Net rank', 'data/unet_f_rank.pt'),
                   ('U-Net rankhard', 'data/unet_f_rankhard.pt')]:
    m = UNet(); m.load_state_dict(torch.load(path, map_location='cpu')); m.eval()
    preds[name] = np.concatenate([tpmodel.predict(m, d['maps'][b:b+64], d['starts'][b:b+64], d['goals'][b:b+64], 'f') for b in range(0, n, 64)])
res = {}
for name, p in preds.items():
    a = []
    for i in range(n):
        pos_m = (d['focal'][i] >= 0.95) & free[i]
        near = binary_dilation(pos_m, structure=np.ones((7, 7))) & free[i] & ~pos_m   # замаас <= 3 нүд
        pos, neg = p[i][pos_m], p[i][near]
        if len(pos) and len(neg):
            a.append(float((pos[:, None] > neg[None, :]).mean()))
    res[name] = float(np.mean(a)); print(f'{name:12s} ойрын AUC = {res[name]:.3f}')
json.dump(res, open('res_ppm_localauc.json', 'w'))
